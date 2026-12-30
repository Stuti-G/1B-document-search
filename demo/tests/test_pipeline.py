"""Pipeline tests with tiny deterministic stubs -- no downloads (T10)."""

import re

import numpy as np
import pytest

from bm25_search import BM25Searcher
from pipeline import LRUCache, SearchPipeline, validate_manifest


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class StubEmbedder:
    model_name = "stub-embedder-v1"

    def encode_query(self, text):
        return np.zeros(8, dtype=np.float32)


class FailingEmbedder:
    model_name = "failing-embedder-v1"

    def encode_query(self, text):
        raise RuntimeError("embedder down")


class StubReranker:
    model_name = "stub-reranker-v1"

    def predict(self, pairs):
        return np.array([len(_tokens(q) & _tokens(d)) for q, d in pairs], dtype=float)


class FailingReranker:
    model_name = "failing-reranker-v1"

    def predict(self, pairs):
        raise RuntimeError("reranker down")


class FailingCache:
    def get(self, key):
        raise RuntimeError("cache down")

    def set(self, key, value):
        raise RuntimeError("cache down")


class StubVectorSearcher:
    """Fake dense search: rank passages by query-token overlap."""

    def __init__(self, passages):
        self.passages = list(passages)
        self.passage_doc_ids = [p["doc_id"] for p in self.passages]
        self.passage_ids = [p["passage_id"] for p in self.passages]

    def _rank(self, query_tokens, indices=None):
        idxs = range(len(self.passages)) if indices is None else list(indices)
        scored = []
        for i in idxs:
            score = float(len(query_tokens & _tokens(self.passages[i]["text"])))
            scored.append((i, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def search_exact_passages(self, query_vec, top_k, allowed_passage_indices=None):
        # note: the stub has no query text; embedder returns zeros, so fall
        # back to scoring by stored token overlap keyed off vector dim only
        # -> tests set query via search_docs path instead. Keep exact simple:
        scored = self._rank(set(), allowed_passage_indices)
        top = scored[:top_k]
        return np.array([i for i, _ in top]), np.array([s for _, s in top], dtype=np.float32)

    def group_hits(self, passage_idx, passage_scores, top_k_docs=100, allowed_doc_ids=None):
        seen, seen_pid = {}, {}
        for p_idx, score in zip(passage_idx, passage_scores):
            if p_idx < 0:
                continue
            d = self.passage_doc_ids[int(p_idx)]
            if allowed_doc_ids is not None and d not in allowed_doc_ids:
                continue
            s = float(score)
            if d not in seen or s > seen[d]:
                seen[d], seen_pid[d] = s, self.passage_ids[int(p_idx)]
        ordered = sorted(seen.items(), key=lambda x: x[1], reverse=True)[:top_k_docs]
        return [d for d, _ in ordered], {d: s for d, s in ordered}, {d: seen_pid[d] for d, _ in ordered}

    def search_docs(self, query_vec, method="bin1_int8", top_k=100, ef=None, allowed_doc_ids=None, allowed_passage_indices=None):
        # note: stub ignores the vector; rank by a fixed token-overlap proxy
        # stored on the instance by tests through `query_hint`
        scored = self._rank(getattr(self, "query_hint", set()))
        idx = np.array([i for i, _ in scored])
        sc = np.array([s for _, s in scored], dtype=np.float32)
        return self.group_hits(idx, sc, top_k_docs=top_k, allowed_doc_ids=allowed_doc_ids)


def make_corpus():
    docs = [
        {"doc_id": "d1", "title": "Roth IRA", "text": "roth ira contribution limits explained", "full_text": "Roth IRA. roth ira contribution limits explained", "acl": ["public"]},
        {"doc_id": "d2", "title": "", "text": "margin buying stocks on credit risks", "full_text": "margin buying stocks on credit risks", "acl": ["public"]},
        {"doc_id": "d3", "title": "", "text": "roth ira team only notes", "full_text": "roth ira team only notes", "acl": ["team-a"]},
        {"doc_id": "d4", "title": "", "text": "dividend investing basics for beginners", "full_text": "dividend investing basics for beginners", "acl": ["public"]},
    ]
    passages = [
        {"passage_id": f"{d['doc_id']}::0", "doc_id": d["doc_id"], "title": d["title"], "text": d["full_text"], "acl": d["acl"]}
        for d in docs
    ]
    return docs, passages


def make_pipeline(**overrides):
    docs, passages = make_corpus()
    # note: threshold 0 forces the oversample/search_docs vector path in tests
    kwargs = dict(
        bm25_searcher=BM25Searcher(docs),
        vector_searcher=StubVectorSearcher(passages),
        embedder=StubEmbedder(),
        reranker=StubReranker(),
        filter_switch_threshold=0,
    )
    kwargs.update(overrides)
    pipe = SearchPipeline(docs, passages, **kwargs)
    pipe.vector.query_hint = {"roth", "ira", "contribution"}
    return pipe


def result_ids(resp):
    return [r["doc_id"] for r in resp["results"]]


def test_basic_search_and_snippets():
    pipe = make_pipeline()
    resp = pipe.search("roth ira contribution", user_groups={"public", "team-a"})
    assert resp["results"][0]["doc_id"] == "d1"
    assert "roth" in resp["results"][0]["snippet"].lower()
    assert resp["cache_hit"] is False
    assert resp["stage_latency_ms"]["search"] >= 0
    assert "total" in resp["stage_latency_ms"]


def test_in_search_acl_filtering_excludes_team_doc():
    pipe = make_pipeline()
    resp = pipe.search("roth ira", user_groups={"public"})
    assert "d3" not in result_ids(resp)


def test_cache_hit_and_user_groups_in_key():
    pipe = make_pipeline()
    first = pipe.search("roth ira contribution", user_groups={"public"})
    second = pipe.search("roth ira contribution", user_groups={"public"})
    assert first["cache_hit"] is False and second["cache_hit"] is True
    # note: different user_groups must miss (cache key includes groups)
    third = pipe.search("roth ira contribution", user_groups={"public", "team-a"})
    assert third["cache_hit"] is False


def test_tombstone_removes_top_hit_even_on_cache_hit():
    pipe = make_pipeline()
    first = pipe.search("roth ira contribution", user_groups={"public", "team-a"})
    top = first["results"][0]["doc_id"]
    second = pipe.search("roth ira contribution", user_groups={"public", "team-a"}, tombstone_ids={top})
    assert second["cache_hit"] is True
    assert top not in result_ids(second)
    assert len(second["results"]) >= 1  # next candidate promoted


def test_embedder_down_falls_back_to_bm25_only():
    pipe = make_pipeline(embedder=FailingEmbedder())
    resp = pipe.search("roth ira contribution", user_groups={"public"})
    assert resp["mode"] == "bm25_only"
    assert "embedder_failed" in resp["degraded"]
    assert resp["results"]


def test_reranker_down_falls_back_to_merged_order():
    pipe = make_pipeline(reranker=FailingReranker())
    resp = pipe.search("roth ira contribution", user_groups={"public", "team-a"})
    assert "reranker_failed" in resp["degraded"]
    assert resp["results"]


def test_cache_error_bypasses_cache():
    pipe = make_pipeline(cache=FailingCache())
    resp = pipe.search("roth ira contribution", user_groups={"public"})
    assert "cache_error_bypass" in resp["degraded"]
    assert resp["results"]


def test_manifest_mismatch_rejected():
    manifest = {"embed_model": "other-model", "dim": 384, "index_version": "fiqa-v1"}
    with pytest.raises(ValueError):
        validate_manifest(manifest, "stub-embedder-v1", 384, "fiqa-v1")
    # note: pipeline construction with a mismatched manifest also rejects
    docs, passages = make_corpus()
    with pytest.raises(ValueError):
        SearchPipeline(
            docs, passages, BM25Searcher(docs),
            embedder=StubEmbedder(), embed_model_name="stub-embedder-v1",
            manifest=manifest,
        )


def test_lru_cache_evicts_oldest():
    cache = LRUCache(maxsize=2)
    cache.set("a", 1)
    cache.set("b", 2)
    _ = cache.get("a")  # touch a -> b becomes oldest
    cache.set("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1 and cache.get("c") == 3
