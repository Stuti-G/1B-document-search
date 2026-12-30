"""Shared retrieval evaluation, fusion, and latency utilities.

note: ported from experiments/metrics.py (logic unchanged) so the demo is
self-contained; minmax/weighted fusion helpers moved here from notebook 04.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def compute_metrics(
    rankings: Dict[str, Sequence[str]],
    qrels: Dict[str, Dict[str, int]],
    k_recall: int = 100,
    k_ndcg: int = 10,
    k_mrr: int = 10,
) -> Dict[str, float]:
    """Compute mean Recall@k_recall, NDCG@k_ndcg, and MRR@k_mrr across queries.

    Args:
        rankings: Mapping query_id -> ordered list of unique doc_ids (best first).
        qrels: Mapping query_id -> {doc_id: relevance_grade}. Only grade > 0 counts.
    """
    recalls: List[float] = []
    ndcgs: List[float] = []
    mrrs: List[float] = []

    for qid, rel_map in qrels.items():
        positives = {doc_id: grade for doc_id, grade in rel_map.items() if grade > 0}
        if not positives:
            continue

        ranked = list(rankings.get(qid, []))

        # note: recall@k checks whether relevant docs survived candidate generation
        hits_k = sum(1 for doc_id in ranked[:k_recall] if doc_id in positives)
        recalls.append(hits_k / len(positives))

        # note: graded NDCG@k with standard (2^rel - 1) gain
        dcg = 0.0
        for idx, doc_id in enumerate(ranked[:k_ndcg]):
            rel = positives.get(doc_id, 0)
            if rel > 0:
                dcg += (2**rel - 1) / math.log2(idx + 2)

        ideal_rels = sorted(positives.values(), reverse=True)[:k_ndcg]
        idcg = sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(ideal_rels))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        # note: MRR@k rewards placing the first relevant doc as high as possible
        rr = 0.0
        for idx, doc_id in enumerate(ranked[:k_mrr]):
            if doc_id in positives:
                rr = 1.0 / (idx + 1)
                break
        mrrs.append(rr)

    if not recalls:
        return {
            f"recall@{k_recall}": 0.0,
            f"ndcg@{k_ndcg}": 0.0,
            f"mrr@{k_mrr}": 0.0,
            "num_queries": 0,
        }

    return {
        f"recall@{k_recall}": float(np.mean(recalls)),
        f"ndcg@{k_ndcg}": float(np.mean(ndcgs)),
        f"mrr@{k_mrr}": float(np.mean(mrrs)),
        "num_queries": len(recalls),
    }


def per_query_ndcg(
    rankings: Dict[str, Sequence[str]],
    qrels: Dict[str, Dict[str, int]],
    k: int = 10,
) -> Dict[str, float]:
    """Return per-query NDCG@k scores for error / win-loss analysis."""
    scores: Dict[str, float] = {}
    for qid, rel_map in qrels.items():
        positives = {doc_id: grade for doc_id, grade in rel_map.items() if grade > 0}
        if not positives:
            continue
        ranked = list(rankings.get(qid, []))[:k]
        dcg = sum(
            (2 ** positives[doc_id] - 1) / math.log2(idx + 2)
            for idx, doc_id in enumerate(ranked)
            if doc_id in positives
        )
        ideal_rels = sorted(positives.values(), reverse=True)[:k]
        idcg = sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(ideal_rels))
        scores[qid] = dcg / idcg if idcg > 0 else 0.0
    return scores


def ann_recall_at_k(
    approx_ids: np.ndarray,
    exact_ids: np.ndarray,
    k: int | None = None,
) -> float:
    """Measure overlap fraction between approximate and exact top-k neighbor arrays."""
    if approx_ids.size == 0 or exact_ids.size == 0:
        return 0.0
    if k is None:
        k = approx_ids.shape[1]
    overlaps = []
    for a_row, e_row in zip(approx_ids[:, :k], exact_ids[:, :k]):
        e_set = set(e_row.tolist())
        e_set.discard(-1)  # note: ignore FAISS sentinel ids when fewer than k results exist
        if not e_set:
            continue
        a_set = set(a_row.tolist())
        a_set.discard(-1)
        overlaps.append(len(a_set & e_set) / len(e_set))
    return float(np.mean(overlaps)) if overlaps else 0.0


def latency_stats(latencies_ms: Sequence[float]) -> Dict[str, float]:
    """Summarize query latencies in milliseconds."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }


def rrf_fuse(
    ranked_lists: Iterable[Sequence[str]],
    k: int = 60,
    top_n: int = 100,
) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion over one or more ordered doc_id lists."""
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        seen = set()
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_n]


def minmax_norm(score_dict: Dict[str, float]) -> Dict[str, float]:
    """Min-max normalize a score dict to [0, 1] (equal scores -> all 1.0)."""
    if not score_dict:
        return {}
    vals = list(score_dict.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {k: 1.0 for k in score_dict}
    return {k: (v - lo) / (hi - lo) for k, v in score_dict.items()}


def weighted_fuse(
    score_dicts: Sequence[Dict[str, float]],
    weights: Sequence[float],
    top_n: int = 100,
) -> List[Tuple[str, float]]:
    """Weighted linear fusion over min-max-normalized score dicts.

    note: BM25 and cosine scores live on different scales, so each list is
    normalized per query before combining (the design-doc trade-off).
    """
    if len(score_dicts) != len(weights):
        raise ValueError("score_dicts and weights must have the same length")
    combined: Dict[str, float] = {}
    for scores, w in zip(score_dicts, weights):
        for doc_id, norm_score in minmax_norm(scores).items():
            combined[doc_id] = combined.get(doc_id, 0.0) + w * norm_score
    return sorted(combined.items(), key=lambda item: item[1], reverse=True)[:top_n]
