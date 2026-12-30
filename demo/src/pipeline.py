"""Integrated online search pipeline (T9): gateway -> understand -> search
(with in-search filtering) -> merge/group -> rerank -> final checks.

note: depends only on duck-typed interfaces (bm25 searcher, vector searcher,
embedder, reranker, cache) so tests can inject tiny deterministic stubs
without downloads, torch, or faiss (T10).
"""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

import config
from data_prep import detect_language
from metrics import rrf_fuse, weighted_fuse

_WS_RE = re.compile(r"\s+")


def normalize_query(query: str) -> str:
    return _WS_RE.sub(" ", (query or "").strip().lower())


def validate_manifest(manifest: dict, embed_model: str, dim: int, index_version: str) -> None:
    """Reject a pipeline built over an incompatible index manifest."""
    mismatches = []
    if manifest.get("embed_model") != embed_model:
        mismatches.append(f"embed_model {manifest.get('embed_model')!r} != {embed_model!r}")
    if int(manifest.get("dim", -1)) != int(dim):
        mismatches.append(f"dim {manifest.get('dim')} != {dim}")
    if manifest.get("index_version") != index_version:
        mismatches.append(f"index_version {manifest.get('index_version')!r} != {index_version!r}")
    if mismatches:
        raise ValueError("incompatible index manifest: " + "; ".join(mismatches))


class LRUCache:
    """Tiny in-process LRU cache: key -> ranked candidate tuples.

    note: stores doc IDs (+ best passage / score), never final results --
    ACL and tombstone final checks always re-run, even on a hit.
    """

    def __init__(self, maxsize: int = 512):
        self.maxsize = maxsize
        self._store: "OrderedDict[object, object]" = OrderedDict()

    def get(self, key):
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def set(self, key, value) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


def make_snippet(text: str, query: str, max_chars: int = 280) -> str:
    """Query-term-centered excerpt from a passage (fallback: text head)."""
    clean = _WS_RE.sub(" ", (text or "").strip())
    if len(clean) <= max_chars:
        return clean
    lower = clean.lower()
    query_terms = [t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) > 2]
    anchor = -1
    for term in query_terms:
        anchor = lower.find(term)
        if anchor >= 0:
            break
    if anchor < 0:
        return clean[:max_chars].rstrip() + "..."
    start = max(0, anchor - 100)
    end = min(len(clean), start + max_chars)
    snippet = clean[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(clean):
        snippet += "..."
    return snippet


class CrossEncoderReranker:
    """Lazy wrapper around sentence-transformers CrossEncoder (top-K only)."""

    def __init__(self, model_name: str = config.RERANK_MODEL, device: str = "cpu", batch_size: int = 64):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device, max_length=512)
        return self._model

    def predict(self, pairs: Sequence[Tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.array([], dtype=np.float32)
        return np.asarray(
            self._load().predict(list(pairs), batch_size=self.batch_size, show_progress_bar=False),
            dtype=np.float64,
        )


class SearchPipeline:
    """Single end-to-end online path with per-stage timing + fallbacks."""

    def __init__(
        self,
        docs: Sequence[dict],
        passages: Sequence[dict],
        bm25_searcher,
        vector_searcher=None,
        embedder=None,
        reranker=None,
        *,
        rerank_k: int = config.DEFAULT_RERANK_K,
        top_k: int = config.TOP_K,
        vector_method: str = config.DEFAULT_VECTOR_METHOD,
        vector_ef: Optional[int] = None,
        fusion: str = "rrf",
        fusion_alpha: float = 0.5,
        bm25_weights: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        filter_switch_threshold: int = config.FILTER_SWITCH_THRESHOLD,
        cache=None,
        index_version: str = config.INDEX_VERSION,
        embed_model_name: str = "",
        rerank_model_name: str = "",
        manifest: Optional[dict] = None,
        expected_dim: Optional[int] = None,
    ):
        self.docs_by_id = {d["doc_id"]: d for d in docs}
        self.passages = list(passages)
        self.passages_by_id = {p["passage_id"]: p for p in self.passages}
        self.passages_by_doc: Dict[str, List[dict]] = {}
        for p in self.passages:
            self.passages_by_doc.setdefault(p["doc_id"], []).append(p)
        self.bm25 = bm25_searcher
        self.vector = vector_searcher
        self.embedder = embedder
        self.reranker = reranker
        self.rerank_k = rerank_k
        self.top_k = top_k
        self.vector_method = vector_method
        self.vector_ef = vector_ef
        self.fusion = fusion
        self.fusion_alpha = fusion_alpha
        self.bm25_weights = bm25_weights
        self.filter_switch_threshold = filter_switch_threshold
        self.cache = cache if cache is not None else LRUCache()
        self.index_version = index_version
        self.embed_model_name = embed_model_name or getattr(embedder, "model_name", "")
        self.rerank_model_name = rerank_model_name or getattr(reranker, "model_name", "")
        self._allowed_passage_cache: Dict[tuple, np.ndarray] = {}
        # note: precomputed ACL group -> doc_id sets so per-query allowed-set
        # construction is a C-speed set union, not a 57k-doc Python scan
        self._docs_by_acl_group: Dict[str, Set[str]] = {}
        for doc in self.docs_by_id.values():
            for group in doc.get("acl", ["public"]):
                self._docs_by_acl_group.setdefault(group, set()).add(doc["doc_id"])

        if manifest is not None:
            dim = expected_dim if expected_dim is not None else int(manifest.get("dim", 0))
            validate_manifest(manifest, self.embed_model_name, dim, index_version)

    # -- helpers -------------------------------------------------------------
    def _allowed_doc_ids(
        self,
        user_groups: Set[str],
        tombstone_ids: Set[str],
        filters: Optional[dict],
    ) -> Set[str]:
        allowed: Set[str] = set()
        for group in user_groups:
            allowed |= self._docs_by_acl_group.get(group, set())
        allowed -= tombstone_ids
        if filters:
            restrict = filters.get("doc_ids") or filters.get("allowed_doc_ids")
            if restrict is not None:
                allowed &= {str(d) for d in restrict}
        return allowed

    def _allowed_passage_indices(self, allowed_doc_ids: Set[str]) -> np.ndarray:
        key = frozenset(allowed_doc_ids)
        cached = self._allowed_passage_cache.get(key)
        if cached is None:
            cached = np.array(
                [i for i, p in enumerate(self.passages) if p["doc_id"] in allowed_doc_ids],
                dtype=np.int64,
            )
            if len(self._allowed_passage_cache) > 16:
                self._allowed_passage_cache.clear()
            self._allowed_passage_cache[key] = cached
        return cached

    def _cache_key(self, norm_query, user_groups, filters):
        filter_key = tuple(sorted((str(k), str(v)) for k, v in (filters or {}).items()))
        return (
            norm_query,
            frozenset(user_groups),
            filter_key,
            self.index_version,
            self.embed_model_name,
            self.rerank_model_name,
            self.vector_method,
            self.vector_ef,
            self.fusion,
            self.fusion_alpha,
            self.rerank_k,
        )

    def _is_allowed(self, doc_id: str, user_groups: Set[str], tombstone_ids: Set[str], filters) -> bool:
        doc = self.docs_by_id.get(doc_id)
        if doc is None or doc_id in tombstone_ids:
            return False
        if not (set(doc.get("acl", ["public"])) & user_groups):
            return False
        if filters:
            restrict = filters.get("doc_ids") or filters.get("allowed_doc_ids")
            if restrict is not None and doc_id not in {str(d) for d in restrict}:
                return False
        return True

    def _candidate_text(self, doc_id: str, best_passage_id: Optional[str]) -> str:
        if best_passage_id and best_passage_id in self.passages_by_id:
            return self.passages_by_id[best_passage_id]["text"]
        doc_passages = self.passages_by_doc.get(doc_id)
        if doc_passages:
            return doc_passages[0]["text"]
        return (self.docs_by_id.get(doc_id, {}).get("full_text") or "")[:1500]

    def _final_checks_and_snippets(self, ordered, query, user_groups, tombstone_ids, filters, top_n, stage):
        results = []
        for cand in ordered:
            if len(results) >= top_n:
                break
            doc_id = cand["doc_id"]
            if not self._is_allowed(doc_id, user_groups, tombstone_ids, filters):
                continue
            doc = self.docs_by_id[doc_id]
            text = self._candidate_text(doc_id, cand.get("best_passage_id"))
            item = {
                "doc_id": doc_id,
                "title": doc.get("title", ""),
                "snippet": make_snippet(text, query),
                "score": cand.get("score"),
                "best_passage_id": cand.get("best_passage_id"),
                "rank": len(results) + 1,
                "acl": list(doc.get("acl", ["public"])),
                "lang": doc.get("lang", "en"),
                "doc_words": len((doc.get("text") or "").split()),
                "passage_count": len(self.passages_by_doc.get(doc_id, [])) or 1,
            }
            if "trace" in cand:
                item["trace"] = cand["trace"]
            results.append(item)
        stage["final"] = (time.perf_counter() - stage["_final_t0"]) * 1000.0 if "_final_t0" in stage else 0.0
        return results

    # -- main entry ------------------------------------------------------------
    def search(
        self,
        query: str,
        user_groups: Optional[Set[str]] = None,
        filters: Optional[dict] = None,
        tombstone_ids: Optional[Set[str]] = None,
        top_n: int = 10,
    ) -> dict:
        stages: Dict[str, float] = {
            "gateway": 0.0, "understand": 0.0, "search": 0.0,
            "merge": 0.0, "rerank": 0.0, "final": 0.0,
        }
        degraded: List[str] = []
        cache_hit = False
        mode = "hybrid_reranked"
        groups = set(user_groups) if user_groups else {"public"}
        tombstones = set(tombstone_ids or set())

        # 1. gateway & cache ----------------------------------------------
        t0 = time.perf_counter()
        norm_query = normalize_query(query)
        cache_key = self._cache_key(norm_query, groups, filters)
        cached = None
        try:
            cached = self.cache.get(cache_key)
        except Exception:
            degraded.append("cache_error_bypass")  # note: cache failure -> direct search
            cached = None
        stages["gateway"] = (time.perf_counter() - t0) * 1000.0

        if cached is not None:
            cache_hit = True
            ordered = [dict(c) for c in cached["candidates"]]
            mode = cached.get("mode", "hybrid_reranked")
            stages["_final_t0"] = time.perf_counter()
            results = self._final_checks_and_snippets(ordered, query, groups, tombstones, filters, top_n, stages)
            stages["total"] = stages["gateway"] + stages["final"]
            return {
                "query": query,
                "results": results,
                "mode": mode,
                "cache_hit": True,
                "degraded": degraded,
                "stage_latency_ms": self._clean_stages(stages),
                "query_lang": cached.get("query_lang"),
                "metrics": self._summarize_turn_metrics(
                    cached.get("funnel", {}), results, top_n
                ),
            }

        # 2. understand -----------------------------------------------------
        t0 = time.perf_counter()
        query_lang = detect_language(query)
        query_vec = None
        if self.embedder is not None and self.vector is not None:
            try:
                query_vec = np.asarray(self.embedder.encode_query(query), dtype=np.float32)
            except Exception:
                # note: embedder failure -> BM25-only degraded mode, still answer
                degraded.append("embedder_failed")
                query_vec = None
                mode = "bm25_only"
        stages["understand"] = (time.perf_counter() - t0) * 1000.0

        # 3. search with in-search filtering --------------------------------
        t0 = time.perf_counter()
        allowed_doc_ids = self._allowed_doc_ids(groups, tombstones, filters)
        bm25_hits = self.bm25.search(
            query, top_k=self.top_k, allowed_doc_ids=allowed_doc_ids, weights=self.bm25_weights
        )
        bm25_ranking = [d for d, _ in bm25_hits]
        bm25_scores = {d: s for d, s in bm25_hits}
        bm25_rank_map = {d: i + 1 for i, d in enumerate(bm25_ranking)}

        vec_ranking: List[str] = []
        vec_scores: Dict[str, float] = {}
        best_passage: Dict[str, str] = {}
        vector_filter_mode = "none"
        allowed_passage_count = 0
        if query_vec is not None:
            allowed_passages = self._allowed_passage_indices(allowed_doc_ids)
            allowed_passage_count = int(len(allowed_passages))
            if len(allowed_passages) < self.filter_switch_threshold:
                # note: small allowed set -> exact scan over the subset only
                vector_filter_mode = "exact_subset_scan"
                idx, sc = self.vector.search_exact_passages(query_vec, min(config.PASSAGE_FETCH, max(len(allowed_passages), 1)), allowed_passages)
                vec_ranking, vec_scores, best_passage = self.vector.group_hits(idx, sc, top_k_docs=self.top_k)
            else:
                vector_filter_mode = "oversample_filter"
                vec_ranking, vec_scores, best_passage = self.vector.search_docs(
                    query_vec,
                    method=self.vector_method,
                    top_k=self.top_k,
                    ef=self.vector_ef,
                    allowed_doc_ids=allowed_doc_ids,
                )
        vec_rank_map = {d: i + 1 for i, d in enumerate(vec_ranking)}
        stages["search"] = (time.perf_counter() - t0) * 1000.0

        # 4. merge & group ----------------------------------------------------
        t0 = time.perf_counter()
        if vec_ranking and bm25_ranking:
            if self.fusion == "weighted":
                fused = weighted_fuse(
                    [bm25_scores, vec_scores],
                    [self.fusion_alpha, 1.0 - self.fusion_alpha],
                    top_n=self.top_k,
                )
                mode = "hybrid_merged"
            else:
                fused = rrf_fuse([bm25_ranking, vec_ranking], k=config.RRF_K, top_n=self.top_k)
                mode = "hybrid_merged"
            merged_scores = dict(fused)
            merged_ranking = [d for d, _ in fused]
        elif vec_ranking:
            merged_ranking, merged_scores = vec_ranking, dict(vec_scores)
            mode = "vector_only"
        else:
            merged_ranking, merged_scores = bm25_ranking, dict(bm25_scores)
            mode = "bm25_only"
        merged_rank_map = {d: i + 1 for i, d in enumerate(merged_ranking)}
        stages["merge"] = (time.perf_counter() - t0) * 1000.0

        # 5. rerank ------------------------------------------------------------
        t0 = time.perf_counter()
        rerank_scores: Dict[str, float] = {}
        candidates = merged_ranking[: self.rerank_k]
        reranked_count = 0
        if self.reranker is not None and candidates:
            try:
                pairs = [(query, self._candidate_text(d, best_passage.get(d))) for d in candidates]
                raw_scores = np.asarray(self.reranker.predict(pairs), dtype=np.float64)
                rerank_scores = {d: float(s) for d, s in zip(candidates, raw_scores)}
                order = sorted(candidates, key=lambda d: rerank_scores[d], reverse=True)
                ordered_ids = order + merged_ranking[self.rerank_k :]
                reranked_count = len(candidates)
                if mode != "bm25_only":
                    mode = "hybrid_reranked"
            except Exception:
                degraded.append("reranker_failed")  # note: fall back to merged order
                ordered_ids = merged_ranking
        else:
            ordered_ids = merged_ranking
            if mode == "hybrid_merged":
                mode = "hybrid_merged"
        stages["rerank"] = (time.perf_counter() - t0) * 1000.0

        ordered = []
        for final_pos, d in enumerate(ordered_ids, start=1):
            in_bm25 = d in bm25_rank_map
            in_vec = d in vec_rank_map
            if in_bm25 and in_vec:
                source = "both"
            elif in_bm25:
                source = "bm25"
            else:
                source = "vector"
            fused_rank = merged_rank_map.get(d)
            ordered.append(
                {
                    "doc_id": d,
                    "best_passage_id": best_passage.get(d),
                    "score": rerank_scores.get(d, merged_scores.get(d)),
                    "trace": {
                        "source": source,
                        "bm25_rank": bm25_rank_map.get(d),
                        "bm25_score": round(bm25_scores[d], 4) if in_bm25 else None,
                        "vec_rank": vec_rank_map.get(d),
                        "vec_score": round(vec_scores[d], 4) if in_vec else None,
                        "fused_rank": fused_rank,
                        "fused_score": round(merged_scores[d], 5) if d in merged_scores else None,
                        "rerank_score": round(rerank_scores[d], 4) if d in rerank_scores else None,
                        "rank_shift": (fused_rank - final_pos) if (fused_rank is not None and reranked_count > 0) else 0,
                    },
                }
            )

        funnel = {
            "total_docs": len(self.docs_by_id),
            "total_passages": len(self.passages),
            "allowed_docs": len(allowed_doc_ids),
            "allowed_passages": allowed_passage_count,
            "tombstoned_docs": len(tombstones),
            "bm25_candidates": len(bm25_ranking),
            "vector_candidates": len(vec_ranking),
            "merged_candidates": len(merged_ranking),
            "reranked_candidates": reranked_count,
            "vector_filter_mode": vector_filter_mode,
            "vector_method": self.vector_method if query_vec is not None else "none",
            "fusion": self.fusion,
            "fusion_alpha": self.fusion_alpha,
            "rerank_k": self.rerank_k,
        }

        # note: cache ranked candidates BEFORE final checks so tombstone/ACL
        # changes still apply on hits (they re-run in the final stage)
        try:
            self.cache.set(
                cache_key,
                {
                    "candidates": [dict(c) for c in ordered[: self.top_k]],
                    "mode": mode,
                    "query_lang": query_lang,
                    "funnel": funnel,
                },
            )
        except Exception:
            if "cache_error_bypass" not in degraded:
                degraded.append("cache_error_bypass")

        # 6. final checks & snippets (always, hit or miss) ---------------------
        stages["_final_t0"] = time.perf_counter()
        results = self._final_checks_and_snippets(ordered, query, groups, tombstones, filters, top_n, stages)
        stages["total"] = sum(v for k, v in stages.items() if not k.startswith("_"))
        return {
            "query": query,
            "results": results,
            "mode": mode,
            "cache_hit": False,
            "degraded": degraded,
            "stage_latency_ms": self._clean_stages(stages),
            "query_lang": query_lang,
            "metrics": self._summarize_turn_metrics(funnel, results, top_n),
        }

    @staticmethod
    def _summarize_turn_metrics(funnel: dict, results: List[dict], top_n: int) -> dict:
        sources = {"bm25": 0, "vector": 0, "both": 0}
        rerank_moved = 0
        max_boost = 0
        for r in results:
            tr = r.get("trace") or {}
            src = tr.get("source")
            if src in sources:
                sources[src] += 1
            shift = tr.get("rank_shift") or 0
            if shift != 0:
                rerank_moved += 1
            if shift > max_boost:
                max_boost = shift
        return {
            "funnel": {**funnel, "returned": len(results), "top_n_requested": top_n},
            "overlap_top_n": sources,
            "rerank_moved_count": rerank_moved,
            "max_rerank_boost": max_boost,
        }

    @staticmethod
    def _clean_stages(stages: Dict[str, float]) -> Dict[str, float]:
        return {k: round(float(v), 3) for k, v in stages.items() if not k.startswith("_")}
