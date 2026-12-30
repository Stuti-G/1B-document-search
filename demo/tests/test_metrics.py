"""Hand-computed unit tests for demo/src/metrics.py (T3)."""

import math

import numpy as np
import pytest

from metrics import (
    ann_recall_at_k,
    compute_metrics,
    latency_stats,
    minmax_norm,
    per_query_ndcg,
    rrf_fuse,
    weighted_fuse,
)


def test_perfect_ranking_scores_one():
    qrels = {"q1": {"d1": 2, "d2": 1}}
    m = compute_metrics({"q1": ["d1", "d2"]}, qrels)
    assert m["recall@100"] == pytest.approx(1.0)
    assert m["ndcg@10"] == pytest.approx(1.0)
    assert m["mrr@10"] == pytest.approx(1.0)
    assert m["num_queries"] == 1


def test_reversed_ranking_hand_computed_ndcg():
    qrels = {"q1": {"d1": 2, "d2": 1}}
    m = compute_metrics({"q1": ["d2", "d1"]}, qrels)
    # DCG = 1/log2(2) + 3/log2(3); IDCG = 3/log2(2) + 1/log2(3)
    dcg = 1 / math.log2(2) + 3 / math.log2(3)
    idcg = 3 / math.log2(2) + 1 / math.log2(3)
    assert m["ndcg@10"] == pytest.approx(dcg / idcg)
    assert m["recall@100"] == pytest.approx(1.0)
    assert m["mrr@10"] == pytest.approx(1.0)  # first relevant is at rank 1


def test_empty_and_missing_rankings_score_zero():
    qrels = {"q1": {"d1": 1}}
    assert compute_metrics({"q1": []}, qrels)["ndcg@10"] == 0.0
    assert compute_metrics({}, qrels)["recall@100"] == 0.0
    assert compute_metrics({}, qrels)["mrr@10"] == 0.0
    assert per_query_ndcg({}, qrels) == {"q1": 0.0}


def test_zero_grade_qrels_are_ignored():
    qrels = {"q1": {"d1": 0, "d2": 1}}
    m = compute_metrics({"q1": ["d1", "d2"]}, qrels)
    assert m["recall@100"] == pytest.approx(1.0)
    assert m["ndcg@10"] == pytest.approx(1.0 / math.log2(3))


def test_ann_recall_ignores_minus_one_sentinels():
    approx = np.array([[1, 2, -1], [5, -1, -1]])
    exact = np.array([[1, 3, 4], [5, 6, 7]])
    # q1: |{1,2} & {1,3,4}| / 3 = 1/3 ; q2: |{5} & {5,6,7}| / 3 = 1/3
    assert ann_recall_at_k(approx, exact, k=3) == pytest.approx(1 / 3)
    assert ann_recall_at_k(approx, exact, k=1) == pytest.approx(1.0)


def test_rrf_ties_and_scoring():
    fused = rrf_fuse([["a", "b"], ["b", "a"]], k=60, top_n=10)
    scores = dict(fused)
    # note: a and b tie at 1/61 + 1/62
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 61 + 1 / 62)
    assert set(scores) == {"a", "b"}


def test_rrf_dedupes_within_a_list():
    fused = rrf_fuse([["a", "a", "b"]], k=60)
    assert dict(fused)["a"] == pytest.approx(1 / 61)
    assert dict(fused)["b"] == pytest.approx(1 / 63)


def test_latency_stats_empty_and_simple():
    assert latency_stats([]) == {
        "mean_ms": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "p99_ms": 0.0,
    }
    s = latency_stats([10.0, 20.0, 30.0])
    assert s["p50_ms"] == pytest.approx(20.0)
    assert s["mean_ms"] == pytest.approx(20.0)


def test_weighted_fuse_normalizes_scales():
    assert minmax_norm({"a": 5.0, "b": 5.0}) == {"a": 1.0, "b": 1.0}
    fused = weighted_fuse([{"a": 100.0, "b": 0.0}, {"b": 1.0, "a": 0.0}], [0.5, 0.5])
    scores = dict(fused)
    assert scores["a"] == pytest.approx(0.5)  # 0.5*1.0 + 0.5*0.0
    assert scores["b"] == pytest.approx(0.5)
