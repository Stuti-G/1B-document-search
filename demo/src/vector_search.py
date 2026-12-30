"""Dense embeddings + FAISS indexes + 1-bit/int8 compression (T7, T8).

note: faiss / sentence-transformers are imported lazily at module level
guard so pipeline unit tests (stubs only) never need downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import config
from metrics import ann_recall_at_k, compute_metrics, latency_stats

MANIFEST_NAME = "index_manifest.json"


def model_slug(embed_model: str, truncate_dim: Optional[int] = None) -> str:
    slug = embed_model.replace("/", "__")
    if truncate_dim:
        slug += f"_d{truncate_dim}"
    return slug


def passages_fingerprint(passage_ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(passage_ids).encode("utf-8")).hexdigest()[:16]


def validate_manifest(manifest: dict, embed_model: str, dim: int, index_version: str) -> None:
    """Reject incompatible index reuse (raises ValueError on mismatch)."""
    mismatches = []
    if manifest.get("embed_model") != embed_model:
        mismatches.append(f"embed_model {manifest.get('embed_model')!r} != {embed_model!r}")
    if int(manifest.get("dim", -1)) != int(dim):
        mismatches.append(f"dim {manifest.get('dim')} != {dim}")
    if manifest.get("index_version") != index_version:
        mismatches.append(f"index_version {manifest.get('index_version')!r} != {index_version!r}")
    if mismatches:
        raise ValueError("incompatible index manifest: " + "; ".join(mismatches))


class Embedder:
    """SentenceTransformer wrapper: L2-normalized, optional Matryoshka truncation."""

    def __init__(
        self,
        model_name: str = config.EMBED_MODEL,
        device: str = "cpu",
        truncate_dim: Optional[int] = None,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.device = device
        self.truncate_dim = truncate_dim
        self.batch_size = batch_size
        self._model = None
        self.dim: Optional[int] = None

    @property
    def slug(self) -> str:
        return model_slug(self.model_name, self.truncate_dim)

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def _encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        kwargs = {
            "batch_size": self.batch_size,
            "show_progress_bar": False,
            "normalize_embeddings": False,
        }
        # note: Qwen3-Embedding uses an instruction prefix for queries
        if is_query and "qwen3" in self.model_name.lower():
            kwargs["prompt_name"] = "query"
        embs = self._load().encode(list(texts), **kwargs).astype(np.float32)
        if self.truncate_dim is not None:
            embs = embs[:, : self.truncate_dim]  # note: truncate before L2-normalizing
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        embs = embs / np.clip(norms, 1e-12, None)
        if self.dim is None:
            self.dim = int(embs.shape[1])
            assert self.dim % 8 == 0, f"dim {self.dim} must be divisible by 8 for 1-bit packing"
        return embs

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, is_query=False)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, is_query=True)

    def encode_query(self, text: str) -> np.ndarray:
        return self._encode([text], is_query=True)[0]


def embedding_cache_paths(embed_model: str, truncate_dim: Optional[int], artifacts_dir: Path) -> Tuple[Path, Path, Path]:
    slug = model_slug(embed_model, truncate_dim)
    return (
        artifacts_dir / f"passage_embs_{slug}.npy",
        artifacts_dir / f"query_embs_{slug}.npy",
        artifacts_dir / MANIFEST_NAME,
    )


def load_or_encode(
    embedder: Embedder,
    passages: Sequence[dict],
    queries: Sequence[dict],
    artifacts_dir: Path = config.ARTIFACTS_FIQA,
    force: bool = False,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Load cached .npy embeddings if the manifest matches, else encode.

    Returns (passage_embs, query_embs, stats) where stats records offline
    throughput and single-query embed latencies.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    p_path, q_path, manifest_path = embedding_cache_paths(
        embedder.model_name, embedder.truncate_dim, artifacts_dir
    )
    passage_ids = [p["passage_id"] for p in passages]
    query_ids = [q["query_id"] for q in queries]
    fingerprint = passages_fingerprint(passage_ids)

    if not force and p_path.exists() and q_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        p_embs = np.load(p_path)
        q_embs = np.load(q_path)
        validate_manifest(manifest, embedder.model_name, int(p_embs.shape[1]), config.INDEX_VERSION)
        if manifest.get("passages_fingerprint") != fingerprint:
            raise ValueError("passage set changed since embeddings were cached; re-encode with --force-embed")
        if list(manifest.get("query_ids", [])) != query_ids:
            raise ValueError("query set/order changed since embeddings were cached; re-encode")
        embedder.dim = int(p_embs.shape[1])
        stats = json.loads((artifacts_dir / "embed_stats.json").read_text(encoding="utf-8")) if (artifacts_dir / "embed_stats.json").exists() else {}
        stats["source"] = "cache"
        print(f"Loaded cached embeddings passages={p_embs.shape} queries={q_embs.shape}")
        return p_embs, q_embs, stats

    t0 = time.perf_counter()
    p_embs = embedder.encode_passages([p["text"] for p in passages])
    passage_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    q_embs = embedder.encode_queries([q["text"] for q in queries])
    query_s = time.perf_counter() - t0

    # note: single-query embed latency (the online path encodes one at a time)
    single_lat: List[float] = []
    for q in queries[: min(50, len(queries))]:
        t0 = time.perf_counter()
        embedder.encode_query(q["text"])
        single_lat.append((time.perf_counter() - t0) * 1000.0)

    np.save(p_path, p_embs)
    np.save(q_path, q_embs)
    dim = int(p_embs.shape[1])
    assert dim % 8 == 0
    manifest = {
        "embed_model": embedder.model_name,
        "truncate_dim": embedder.truncate_dim,
        "dim": dim,
        "index_version": config.INDEX_VERSION,
        "num_passages": len(passages),
        "num_queries": len(queries),
        "passages_fingerprint": fingerprint,
        "query_ids": query_ids,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    stats = {
        "source": "encoded",
        "embed_model": embedder.model_name,
        "device": embedder.device,
        "dim": dim,
        "passage_encode_s": round(passage_s, 2),
        "passages_per_sec": round(len(passages) / passage_s, 1) if passage_s else 0.0,
        "query_encode_s": round(query_s, 2),
        "single_query_embed_ms": latency_stats(single_lat),
        "batch_size": embedder.batch_size,
    }
    (artifacts_dir / "embed_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Encoded {len(passages):,} passages in {passage_s:.1f}s ({stats['passages_per_sec']}/s)")
    return p_embs, q_embs, stats


# --------------------------------------------------------------------------
# quantization helpers (notebook 03, lines: to_binary / to_int8)
# --------------------------------------------------------------------------

def to_binary(vecs: np.ndarray) -> np.ndarray:
    return np.packbits((vecs >= 0).astype(np.uint8), axis=1)


def quantize_int8(vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # note: symmetric per-vector int8 quantization (one float32 scale per vector)
    scales = np.max(np.abs(vecs), axis=1, keepdims=True) / 127.0
    scales = np.where(scales == 0, 1.0, scales).astype(np.float32)
    q = np.clip(np.round(vecs / scales), -127, 127).astype(np.int8)
    return q, scales.squeeze(1).astype(np.float32)


# --------------------------------------------------------------------------
# VectorSearcher
# --------------------------------------------------------------------------

class VectorSearcher:
    """FAISS indexes over passages, grouped back to documents.

    Methods: exact (IndexFlatIP ground truth), hnsw_fp32 (IndexHNSWFlat),
    bin1_int8 (IndexBinaryHNSW -> oversample -> int8 rescore).
    """

    def __init__(self, passage_embs: np.ndarray, passages: Sequence[dict]):
        import faiss

        self._faiss = faiss
        self.passage_embs = np.ascontiguousarray(passage_embs, dtype=np.float32)
        self.passages = list(passages)
        self.passage_doc_ids = [p["doc_id"] for p in self.passages]
        self.passage_ids = [p["passage_id"] for p in self.passages]
        self.dim = int(self.passage_embs.shape[1])
        self.doc_of_passage = np.array(self.passage_doc_ids, dtype=object)

        self.flat_index = faiss.IndexFlatIP(self.dim)
        self.flat_index.add(self.passage_embs)

        self.hnsw_index = faiss.IndexHNSWFlat(self.dim, 32, faiss.METRIC_INNER_PRODUCT)
        self.hnsw_index.hnsw.efConstruction = 100
        self.hnsw_index.add(self.passage_embs)

        self.passage_bin = to_binary(self.passage_embs)
        self.bin_index = faiss.IndexBinaryHNSW(self.dim, 32)
        self.bin_index.hnsw.efConstruction = 100
        self.bin_index.add(self.passage_bin)

        self.int8_vecs, self.int8_scales = quantize_int8(self.passage_embs)

    # -- persistence -------------------------------------------------------
    def save(self, artifacts_dir: Path) -> None:
        faiss = self._faiss
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.hnsw_index, str(artifacts_dir / "hnsw_fp32.index"))
        faiss.write_index_binary(self.bin_index, str(artifacts_dir / "hnsw_binary.index"))
        np.save(artifacts_dir / "int8_vecs.npy", self.int8_vecs)
        np.save(artifacts_dir / "int8_scales.npy", self.int8_scales)
        print(f"Saved FAISS indexes + int8 store to {artifacts_dir}")

    @classmethod
    def load(cls, passage_embs: np.ndarray, passages: Sequence[dict], artifacts_dir: Path) -> "VectorSearcher":
        instance = cls.__new__(cls)
        import faiss

        instance._faiss = faiss
        instance.passage_embs = np.ascontiguousarray(passage_embs, dtype=np.float32)
        instance.passages = list(passages)
        instance.passage_doc_ids = [p["doc_id"] for p in instance.passages]
        instance.passage_ids = [p["passage_id"] for p in instance.passages]
        instance.dim = int(instance.passage_embs.shape[1])
        instance.doc_of_passage = np.array(instance.passage_doc_ids, dtype=object)
        instance.flat_index = faiss.IndexFlatIP(instance.dim)
        instance.flat_index.add(instance.passage_embs)
        instance.hnsw_index = faiss.read_index(str(artifacts_dir / "hnsw_fp32.index"))
        instance.bin_index = faiss.read_index_binary(str(artifacts_dir / "hnsw_binary.index"))
        instance.passage_bin = to_binary(instance.passage_embs)
        instance.int8_vecs = np.load(artifacts_dir / "int8_vecs.npy")
        instance.int8_scales = np.load(artifacts_dir / "int8_scales.npy")
        return instance

    # -- raw passage searches ----------------------------------------------
    @staticmethod
    def _q(query_vec: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))

    def search_exact_passages(
        self,
        query_vec: np.ndarray,
        top_k: int,
        allowed_passage_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact IP search; with an allowed subset, scans only that subset
        (the pipeline's in-search filter path for small allowed sets)."""
        if allowed_passage_indices is None:
            scores, idx = self.flat_index.search(self._q(query_vec), top_k)
            return idx[0], scores[0]
        allowed = np.asarray(allowed_passage_indices)
        if len(allowed) == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        sub_scores = self.passage_embs[allowed] @ query_vec.astype(np.float32)
        k = int(min(top_k, len(allowed)))
        top_local = np.argpartition(sub_scores, -k)[-k:] if k < len(sub_scores) else np.arange(len(sub_scores))
        top_local = top_local[np.argsort(sub_scores[top_local])[::-1]]
        return allowed[top_local], sub_scores[top_local]

    def search_hnsw_passages(self, query_vec: np.ndarray, top_k: int, ef: int) -> Tuple[np.ndarray, np.ndarray]:
        self.hnsw_index.hnsw.efSearch = int(ef)
        scores, idx = self.hnsw_index.search(self._q(query_vec), top_k)
        return idx[0], scores[0]

    def search_binary_passages(
        self, query_vec: np.ndarray, fetch: int, ef: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.bin_index.hnsw.efSearch = int(ef)
        q_bin = to_binary(self._q(query_vec))
        ham, idx = self.bin_index.search(q_bin, int(fetch))
        order = np.argsort(ham[0])  # note: lower Hamming = better
        return idx[0][order], -ham[0][order].astype(np.float32)

    def rescore_int8(self, query_vec: np.ndarray, candidate_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        valid = candidate_idx[candidate_idx >= 0]
        if len(valid) == 0:
            return valid, np.array([], dtype=np.float32)
        vecs = self.int8_vecs[valid].astype(np.float32) * self.int8_scales[valid, None]
        scores = vecs @ query_vec.astype(np.float32)
        order = np.argsort(scores)[::-1]
        return valid[order], scores[order]

    def search_binary_int8_passages(
        self,
        query_vec: np.ndarray,
        fetch: int,
        ef: int,
        rescore_top_k: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cand_idx, _ = self.search_binary_passages(query_vec, fetch, ef)
        idx, scores = self.rescore_int8(query_vec, cand_idx)
        if rescore_top_k is not None:
            idx, scores = idx[:rescore_top_k], scores[:rescore_top_k]
        return idx, scores

    # -- grouping ------------------------------------------------------------
    def group_hits(
        self,
        passage_idx: np.ndarray,
        passage_scores: np.ndarray,
        top_k_docs: int = config.TOP_K,
        allowed_doc_ids: Optional[set] = None,
    ) -> Tuple[List[str], Dict[str, float], Dict[str, str]]:
        """Group passage hits by doc_id keeping each doc's best passage."""
        seen: Dict[str, float] = {}
        seen_pid: Dict[str, str] = {}
        for p_idx, score in zip(passage_idx, passage_scores):
            if p_idx < 0:
                continue
            d_id = self.passage_doc_ids[int(p_idx)]
            if allowed_doc_ids is not None and d_id not in allowed_doc_ids:
                continue
            s = float(score)
            if d_id not in seen or s > seen[d_id]:
                seen[d_id] = s
                seen_pid[d_id] = self.passage_ids[int(p_idx)]
        ordered = sorted(seen.items(), key=lambda x: x[1], reverse=True)[:top_k_docs]
        return [d for d, _ in ordered], {d: s for d, s in ordered}, {d: seen_pid[d] for d, _ in ordered}

    # -- unified doc-level search --------------------------------------------
    def search_docs(
        self,
        query_vec: np.ndarray,
        method: str = config.DEFAULT_VECTOR_METHOD,
        top_k: int = config.TOP_K,
        ef: Optional[int] = None,
        allowed_doc_ids: Optional[set] = None,
        allowed_passage_indices: Optional[np.ndarray] = None,
    ) -> Tuple[List[str], Dict[str, float], Dict[str, str]]:
        """Return (doc_ranking, doc_scores, best_passage_by_doc).

        note: with an allowed set, the binary path oversamples (fetch x4)
        before filtering so ACL filtering does not starve the top-k.
        """
        fetch = min(config.PASSAGE_FETCH, len(self.passages))
        if method == "exact":
            idx, scores = self.search_exact_passages(query_vec, fetch, allowed_passage_indices)
        elif method == "hnsw_fp32":
            # note: HNSW has no in-search filter; oversample then group-filter
            want = fetch * 4 if allowed_doc_ids is not None else fetch
            idx, scores = self.search_hnsw_passages(query_vec, min(want, len(self.passages)), ef or config.FP32_DEFAULT_EF)
        elif method == "bin1_int8":
            want = config.OVERSAMPLE_BINARY * 4 if allowed_doc_ids is not None else config.OVERSAMPLE_BINARY
            want = min(want, len(self.passages))
            idx, scores = self.search_binary_int8_passages(query_vec, want, ef or config.BIN_DEFAULT_EF, rescore_top_k=fetch)
        else:
            raise ValueError(f"unknown vector method: {method!r}")
        return self.group_hits(idx, scores, top_k_docs=top_k, allowed_doc_ids=allowed_doc_ids)


def bytes_per_vector(method: str, dim: int) -> int:
    if method in ("exact", "hnsw_fp32"):
        return dim * 4
    if method == "bin1_raw":
        return dim // 8
    # note: 1-bit in RAM (dim/8) + int8 on disk (dim) + float32 scale (4)
    return (dim // 8) + dim + 4


def evaluate_vector_variants(
    searcher: VectorSearcher,
    query_embs: np.ndarray,
    query_ids: Sequence[str],
    qrels: Dict[str, Dict[str, int]],
) -> Tuple[List[dict], Dict[str, dict]]:
    """Exact ground truth + fp32 HNSW sweep + binary/int8 sweep on one split.

    Returns summary rows and per-method outputs for the *default* methods
    (keys: exact, hnsw_fp32_default, bin1_int8_default).
    """
    fetch = min(config.PASSAGE_FETCH, len(searcher.passages))
    rows: List[dict] = []
    outputs: Dict[str, dict] = {}

    # exact ground truth (also supplies ANN-recall reference passage ids)
    exact_I = np.full((len(query_embs), fetch), -1, dtype=np.int64)
    exact_rankings: Dict[str, List[str]] = {}
    exact_scores: Dict[str, Dict[str, float]] = {}
    exact_best: Dict[str, Dict[str, str]] = {}
    lat: List[float] = []
    for i, qid in enumerate(query_ids):
        t0 = time.perf_counter()
        idx, scores = searcher.search_exact_passages(query_embs[i], fetch)
        lat.append((time.perf_counter() - t0) * 1000.0)
        exact_I[i, : len(idx)] = idx
        r, s, b = searcher.group_hits(idx, scores)
        exact_rankings[qid], exact_scores[qid], exact_best[qid] = r, s, b
    rows.append({"method": "exact_flat_fp32", "efSearch": None,
                 "ann_recall@100": 1.0, "bytes_per_vec": bytes_per_vector("exact", searcher.dim),
                 **compute_metrics(exact_rankings, qrels), **latency_stats(lat)})
    outputs["exact"] = {"rankings": exact_rankings, "scores": exact_scores, "best_passage": exact_best}

    def run_passage_search(fn, method_name, ef, bpp):
        lat_list: List[float] = []
        I_all = np.full((len(query_embs), fetch), -1, dtype=np.int64)
        rankings: Dict[str, List[str]] = {}
        scores_out: Dict[str, Dict[str, float]] = {}
        best_out: Dict[str, Dict[str, str]] = {}
        for i, qid in enumerate(query_ids):
            t0 = time.perf_counter()
            idx, scores = fn(query_embs[i])
            lat_list.append((time.perf_counter() - t0) * 1000.0)
            I_all[i, : min(fetch, len(idx))] = idx[:fetch]
            r, s, b = searcher.group_hits(idx, scores)
            rankings[qid], scores_out[qid], best_out[qid] = r, s, b
        row = {"method": method_name, "efSearch": ef,
               "ann_recall@100": ann_recall_at_k(I_all, exact_I, k=100),
               "bytes_per_vec": bpp, **compute_metrics(rankings, qrels), **latency_stats(lat_list)}
        rows.append(row)
        return row, {"rankings": rankings, "scores": scores_out, "best_passage": best_out}

    for ef in config.FP32_EF_SWEEP:
        row, out = run_passage_search(
            lambda v, ef=ef: searcher.search_hnsw_passages(v, fetch, ef),
            f"hnsw_fp32_ef{ef}", ef, bytes_per_vector("hnsw_fp32", searcher.dim),
        )
        if ef == config.FP32_DEFAULT_EF:
            outputs["hnsw_fp32_default"] = out

    fetch_bin = min(config.OVERSAMPLE_BINARY, len(searcher.passages))
    for ef in config.BIN_EF_SWEEP:
        run_passage_search(
            lambda v, ef=ef: searcher.search_binary_passages(v, fetch_bin, ef),
            f"bin1_hnsw_raw_ef{ef}", ef, bytes_per_vector("bin1_raw", searcher.dim),
        )
        row, out = run_passage_search(
            lambda v, ef=ef: searcher.search_binary_int8_passages(v, fetch_bin, ef, rescore_top_k=fetch),
            f"bin1_hnsw_int8_rescore_ef{ef}", ef, bytes_per_vector("bin1_int8", searcher.dim),
        )
        if ef == config.BIN_DEFAULT_EF:
            outputs["bin1_int8_default"] = out
            outputs["bin1_int8_selected_row"] = row  # type: ignore[assignment]

    return rows, outputs


def run_vector(
    embed_model: str = config.EMBED_MODEL,
    truncate_dim: Optional[int] = None,
    device: str = "cpu",
    prepared_dir: Path = config.PREPARED_DIR,
    artifacts_dir: Path = config.ARTIFACTS_FIQA,
    force_embed: bool = False,
) -> dict:
    """Encode (or reuse cache), build+save indexes, evaluate variants on dev.

    Selection happens on dev qrels; test rankings for the selected variant
    (+ exact / fp32-default for the ablation) are computed afterwards.
    """
    from data_prep import load_jsonl

    passages = load_jsonl(prepared_dir / "passages.jsonl")
    queries = load_jsonl(prepared_dir / "queries.jsonl")
    qrels_dev = json.loads((prepared_dir / "qrels_dev.json").read_text(encoding="utf-8"))
    qrels_test = json.loads((prepared_dir / "qrels_test.json").read_text(encoding="utf-8"))

    embedder = Embedder(model_name=embed_model, device=device, truncate_dim=truncate_dim)
    p_embs, q_embs, embed_stats = load_or_encode(embedder, passages, queries, artifacts_dir, force=force_embed)
    dim = int(p_embs.shape[1])
    print(f"Embeddings: passages={p_embs.shape} queries={q_embs.shape} dim={dim}")

    # note: reuse saved indexes when the cached embeddings were reused
    hnsw_path = artifacts_dir / "hnsw_fp32.index"
    bin_path = artifacts_dir / "hnsw_binary.index"
    int8_path = artifacts_dir / "int8_vecs.npy"
    if hnsw_path.exists() and bin_path.exists() and int8_path.exists() and not force_embed and embed_stats.get("source") == "cache":
        searcher = VectorSearcher.load(p_embs, passages, artifacts_dir)
        print("Loaded saved FAISS indexes")
    else:
        t0 = time.perf_counter()
        searcher = VectorSearcher(p_embs, passages)
        print(f"Built FAISS indexes in {time.perf_counter() - t0:.1f}s")
        searcher.save(artifacts_dir)

    query_ids = [q["query_id"] for q in queries]
    qid_to_row = {q: i for i, q in enumerate(query_ids)}

    def split_embs(qrels):
        ids = [q for q in query_ids if q in qrels]
        return q_embs[[qid_to_row[q] for q in ids]], ids

    dev_embs, dev_ids = split_embs(qrels_dev)
    t0 = time.perf_counter()
    dev_rows, dev_outputs = evaluate_vector_variants(searcher, dev_embs, dev_ids, qrels_dev)
    print(f"Dev vector evaluation ({len(dev_ids)} queries) in {time.perf_counter() - t0:.1f}s")

    # note: select the binary+int8 ef on dev (best NDCG, tie -> smaller ef)
    bin_rows = [r for r in dev_rows if r["method"].startswith("bin1_hnsw_int8_rescore")]
    selected_row = sorted(bin_rows, key=lambda r: (-r["ndcg@10"], r["p95_ms"]))[0]
    selected_ef = int(selected_row["efSearch"])
    selected_method = f"bin1_int8_ef{selected_ef}"
    print(f"Selected vector variant on dev: {selected_method}")

    test_embs, test_ids = split_embs(qrels_test)
    test_rows, test_outputs = evaluate_vector_variants(searcher, test_embs, test_ids, qrels_test)

    # note: if dev picked a non-default ef, recompute its test rankings
    if selected_ef != config.BIN_DEFAULT_EF:
        rankings, scores, best = {}, {}, {}
        for i, qid in enumerate(test_ids):
            idx, sc = searcher.search_binary_int8_passages(
                test_embs[i], min(config.OVERSAMPLE_BINARY, len(searcher.passages)), selected_ef,
                rescore_top_k=min(config.PASSAGE_FETCH, len(searcher.passages)),
            )
            r, s, b = searcher.group_hits(idx, sc)
            rankings[qid], scores[qid], best[qid] = r, s, b
    else:
        rankings = test_outputs["bin1_int8_default"]["rankings"]
        scores = test_outputs["bin1_int8_default"]["scores"]
        best = test_outputs["bin1_int8_default"]["best_passage"]

    payload = {
        "embed_model": embed_model,
        "truncate_dim": truncate_dim,
        "dim": dim,
        "selected_method": selected_method,
        "selected_ef": selected_ef,
        "embed_stats": embed_stats,
        "dev_summary_rows": dev_rows,
        "test_summary_rows": test_rows,
        "selected_dev_row": selected_row,
        "selected_test_rankings": rankings,
        "selected_test_scores": scores,
        "selected_test_best_passage": best,
        "exact_test_rankings": test_outputs["exact"]["rankings"],
        "hnsw_fp32_test_rankings": test_outputs["hnsw_fp32_default"]["rankings"],
        "hnsw_fp32_test_scores": test_outputs["hnsw_fp32_default"]["scores"],
        "hnsw_fp32_test_best_passage": test_outputs["hnsw_fp32_default"]["best_passage"],
    }
    with (artifacts_dir / "vector_results.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Saved {artifacts_dir / 'vector_results.json'}")
    return payload


def resolve_embed_model(name: str) -> Tuple[str, Optional[int]]:
    """Map a CLI model choice to (model_name, truncate_dim)."""
    if name == "qwen3":
        return config.QWEN_EMBED_MODEL, config.QWEN_TRUNCATE_DIM
    if name == "minilm":
        return config.EMBED_MODEL, None
    return name, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed-model", default="minilm", help="'minilm' (default), 'qwen3', or a HF model id")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-embed", action="store_true")
    args = parser.parse_args()
    model, truncate = resolve_embed_model(args.embed_model)
    run_vector(embed_model=model, truncate_dim=truncate, device=args.device, force_embed=args.force_embed)


if __name__ == "__main__":
    main()
