"""Evaluation, E2E latency, slices, miss analysis, acceptance (T11-T14).

note: tuning (BM25 variant, fusion, efSearch, rerank K, filter-switch
threshold) happens on DEV qrels only. Test qrels are then evaluated once
for the ablation + pipeline latency report.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import config
from bm25_search import VARIANTS, BM25Searcher, evaluate_variants
from data_prep import load_jsonl
from metrics import (
    compute_metrics,
    latency_stats,
    minmax_norm,
    per_query_ndcg,
    rrf_fuse,
    weighted_fuse,
)
from pipeline import CrossEncoderReranker, LRUCache, SearchPipeline


# ---------------------------------------------------------------------------
# fusion tuning on dev
# ---------------------------------------------------------------------------

def fuse_all(
    bm25_rankings: Dict[str, List[str]],
    bm25_scores: Dict[str, Dict[str, float]],
    vec_rankings: Dict[str, List[str]],
    vec_scores: Dict[str, Dict[str, float]],
    qrels: Dict[str, Dict[str, int]],
) -> Tuple[List[dict], Dict[str, Dict[str, List[str]]]]:
    """RRF + weighted alphas evaluated on the given split."""
    rows: List[dict] = []
    outputs: Dict[str, Dict[str, List[str]]] = {}

    rrf_rankings: Dict[str, List[str]] = {}
    lat: List[float] = []
    for qid in qrels:
        t0 = time.perf_counter()
        fused = rrf_fuse(
            [bm25_rankings.get(qid, []), vec_rankings.get(qid, [])],
            k=config.RRF_K, top_n=config.TOP_K,
        )
        lat.append((time.perf_counter() - t0) * 1000.0)
        rrf_rankings[qid] = [d for d, _ in fused]
    rows.append({"method": f"hybrid_rrf_k{config.RRF_K}", **compute_metrics(rrf_rankings, qrels), **latency_stats(lat)})
    outputs["rrf"] = rrf_rankings

    for alpha in config.FUSION_ALPHAS:
        rankings: Dict[str, List[str]] = {}
        lat = []
        for qid in qrels:
            t0 = time.perf_counter()
            fused = weighted_fuse(
                [bm25_scores.get(qid, {}), vec_scores.get(qid, {})],
                [alpha, 1.0 - alpha], top_n=config.TOP_K,
            )
            lat.append((time.perf_counter() - t0) * 1000.0)
            rankings[qid] = [d for d, _ in fused]
        key = f"weighted_a{alpha}"
        rows.append({"method": f"hybrid_weighted_a{alpha}", **compute_metrics(rankings, qrels), **latency_stats(lat)})
        outputs[key] = rankings
    return rows, outputs


def fusion_choice(name: str) -> Tuple[str, float]:
    if name == "rrf":
        return "rrf", 0.5
    return "weighted", float(name.rsplit("a", 1)[-1])


# ---------------------------------------------------------------------------
# rerank sweep (true per-K inference, notebook 04 style)
# ---------------------------------------------------------------------------

def rerank_sweep(
    reranker,
    queries_by_id: Dict[str, str],
    fused_rankings: Dict[str, List[str]],
    best_passage_by_query: Dict[str, Dict[str, str]],
    passages_by_id: Dict[str, dict],
    docs_by_id: Dict[str, dict],
    qrels: Dict[str, Dict[str, int]],
    ks: Sequence[int] = config.RERANK_K_SWEEP,
) -> Tuple[List[dict], Dict[int, Dict[str, List[str]]]]:
    """Score pairs[:K] separately per K so latency reflects true K inference."""
    lat_by_k: Dict[int, List[float]] = {k: [] for k in ks}
    outputs: Dict[int, Dict[str, List[str]]] = {k: {} for k in ks}

    for qid in qrels:
        qtext = queries_by_id.get(qid, "")
        cands = fused_rankings.get(qid, [])[: config.TOP_K]
        pairs = []
        for d in cands:
            pid = best_passage_by_query.get(qid, {}).get(d)
            if pid and pid in passages_by_id:
                text = passages_by_id[pid]["text"]
            else:
                text = (docs_by_id.get(d, {}).get("full_text") or "")[:1500]
            pairs.append((qtext, text))
        for k in ks:
            t0 = time.perf_counter()
            scores_k = reranker.predict(pairs[:k])
            lat_by_k[k].append((time.perf_counter() - t0) * 1000.0)
            order = np.argsort(scores_k)[::-1]
            outputs[k][qid] = [cands[i] for i in order] + cands[k:]

    rows = []
    for k in ks:
        rows.append(
            {
                "method": f"hybrid_rerank_top{k}",
                "rerank_k": k,
                **compute_metrics(outputs[k], qrels),
                **latency_stats(lat_by_k[k]),
            }
        )
    return rows, outputs


def choose_rerank_k(dev_rows: List[dict]) -> int:
    """Smallest K within 0.005 NDCG of the best (latency-aware rule)."""
    best_ndcg = max(r["ndcg@10"] for r in dev_rows)
    eligible = [r for r in dev_rows if r["ndcg@10"] >= best_ndcg - 0.005]
    return int(min(eligible, key=lambda r: r["rerank_k"])["rerank_k"])


# ---------------------------------------------------------------------------
# filter-switch threshold heuristic (dev-side timing probe)
# ---------------------------------------------------------------------------

def tune_filter_switch_threshold(vector_searcher, sample_query_vecs: np.ndarray) -> dict:
    """Time exact subset scans vs binary oversample search by allowed size.

    note: heuristic decision recorded in the summary -- pick the largest
    probed subset size whose exact-scan p95 stays within 1.5x the binary
    oversample p95; clamp to [500, 20000].
    """
    n = len(vector_searcher.passages)
    sizes = [s for s in (500, 1000, 2000, 5000, 10000, 20000) if s < n]
    bin_lat: List[float] = []
    for v in sample_query_vecs:
        t0 = time.perf_counter()
        vector_searcher.search_binary_int8_passages(v, config.OVERSAMPLE_BINARY, config.BIN_DEFAULT_EF)
        bin_lat.append((time.perf_counter() - t0) * 1000.0)
    bin_p95 = latency_stats(bin_lat)["p95_ms"]

    chosen = sizes[0] if sizes else config.FILTER_SWITCH_THRESHOLD
    probes = []
    rng = np.random.default_rng(config.SEED)
    for size in sizes:
        subset = np.sort(rng.choice(n, size=size, replace=False))
        lat: List[float] = []
        for v in sample_query_vecs:
            t0 = time.perf_counter()
            vector_searcher.search_exact_passages(v, config.PASSAGE_FETCH, subset)
            lat.append((time.perf_counter() - t0) * 1000.0)
        p95 = latency_stats(lat)["p95_ms"]
        probes.append({"allowed_passages": size, "exact_p95_ms": round(p95, 3)})
        if p95 <= 1.5 * max(bin_p95, 1e-9):
            chosen = size
    return {"threshold": int(chosen), "binary_oversample_p95_ms": round(bin_p95, 3), "probes": probes,
            "method": "largest probed subset with exact p95 <= 1.5x binary oversample p95 (clamped)"}


# ---------------------------------------------------------------------------
# slices + miss analysis
# ---------------------------------------------------------------------------

NEGATION_RE = re.compile(r"\b(not|never|without|n'?t|no)\b", re.IGNORECASE)
CODE_RE = re.compile(r"\d|[A-Z]{2,}")


def slice_ndcg(query_ids, queries_by_id, bm25_rankings, final_rankings, qrels) -> dict:
    def mean_ndcg(rankings, ids):
        sub_qrels = {q: qrels[q] for q in ids if q in qrels}
        if not sub_qrels:
            return None
        return compute_metrics({q: rankings.get(q, []) for q in sub_qrels}, sub_qrels)["ndcg@10"]

    all_ids = list(qrels)
    slices = {
        "short_query_le5_words": [q for q in all_ids if len(queries_by_id.get(q, "").split()) <= 5],
        "long_query_gt5_words": [q for q in all_ids if len(queries_by_id.get(q, "").split()) > 5],
        "code_ticker_number_query": [q for q in all_ids if CODE_RE.search(queries_by_id.get(q, ""))],
        "quoted_phrase_query": [q for q in all_ids if '"' in queries_by_id.get(q, "")],
        "negation_query": [q for q in all_ids if NEGATION_RE.search(queries_by_id.get(q, ""))],
    }
    out = {}
    for name, ids in slices.items():
        out[name] = {
            "num_queries": len(ids),
            "bm25_ndcg@10": mean_ndcg(bm25_rankings, ids),
            "final_ndcg@10": mean_ndcg(final_rankings, ids),
        }
    out["language"] = {"num_queries": 0, "note": "N/A: FiQA-2018 is English-only in this demo"}
    return out


def miss_analysis(
    qrels,
    fused_rankings,
    final_rankings,
    docs_by_id,
    passages_by_doc_count: Dict[str, int],
) -> dict:
    """Cause-based classification for zero/low final NDCG queries."""
    final_ndcg = per_query_ndcg(final_rankings, qrels, k=10)
    corpus_avg_words = (
        sum(len(d["text"].split()) for d in docs_by_id.values()) / len(docs_by_id) if docs_by_id else 0.0
    )
    top10_lens = [
        len(docs_by_id[d]["text"].split())
        for ranking in final_rankings.values()
        for d in ranking[:10]
        if d in docs_by_id
    ]
    avg_top10_words = sum(top10_lens) / len(top10_lens) if top10_lens else 0.0

    counts = {"generation_miss": 0, "ranking_miss": 0, "ranking_miss_long_doc": 0, "filter_miss": 0, "hit": 0}
    examples: Dict[str, List[str]] = {k: [] for k in counts}
    for qid, rel_map in qrels.items():
        positives = {d for d, g in rel_map.items() if g > 0}
        if not positives:
            continue
        if final_ndcg.get(qid, 0.0) > 0:
            counts["hit"] += 1
            continue
        fused_top100 = set(fused_rankings.get(qid, [])[:100])
        if not (positives & fused_top100):
            cat = "generation_miss"
        elif all(passages_by_doc_count.get(d, 1) > 1 for d in positives & fused_top100):
            cat = "ranking_miss_long_doc"
        else:
            cat = "ranking_miss"
        counts[cat] += 1
        if len(examples[cat]) < 5:
            examples[cat].append(qid)

    total_zero = counts["generation_miss"] + counts["ranking_miss"] + counts["ranking_miss_long_doc"] + counts["filter_miss"]
    return {
        "classification_of_zero_ndcg_queries": counts,
        "num_zero_ndcg_queries": total_zero,
        "examples": {k: v for k, v in examples.items() if v},
        "avg_doc_words_corpus": round(corpus_avg_words, 2),
        "avg_doc_words_final_top10": round(avg_top10_words, 2),
        "long_doc_bias_note": (
            "top-10 docs longer than corpus average suggests grouping by best "
            "passage may favour long documents (design-doc trade-off)"
            if avg_top10_words > corpus_avg_words * 1.1
            else "no strong long-document bias observed in top-10 lengths"
        ),
        "priority": "generation (not in fused top-100) > ranking long-doc (relevant only in multi-passage docs) > ranking; filter misses quantified in the ACL slice",
    }


def acl_slice(final_rankings, docs_by_id, qrels) -> dict:
    """Simulated final-check ACL slice: public-only vs all-groups users."""
    def filtered(rankings, groups):
        out = {}
        for qid, ranking in rankings.items():
            out[qid] = [d for d in ranking if d in docs_by_id and set(docs_by_id[d]["acl"]) & groups]
        return out

    public_rankings = filtered(final_rankings, {"public"})
    return {
        "public_only_ndcg@10": compute_metrics(public_rankings, qrels)["ndcg@10"],
        "all_groups_ndcg@10": compute_metrics(final_rankings, qrels)["ndcg@10"],
        "note": "simulated by re-applying ACL final checks to ablation rankings (no extra model runs)",
    }


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def save_plots(ablation_rows, vector_dev_rows, latency_cold, figs_dir: Path) -> List[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # fig 1: ablation quality
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = [r["stage"] for r in ablation_rows]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, [r["ndcg@10"] for r in ablation_rows], 0.4, label="NDCG@10")
    ax.bar(x + 0.2, [r["recall@100"] for r in ablation_rows], 0.4, label="Recall@100")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Ablation (FiQA-2018 test, dev-tuned config)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = figs_dir / "ablation.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    saved.append(str(p))

    # fig 2: ef vs ANN recall (dev)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fp32 = [r for r in vector_dev_rows if r["method"].startswith("hnsw_fp32")]
    binr = [r for r in vector_dev_rows if r["method"].startswith("bin1_hnsw_int8")]
    if fp32:
        axes[0].plot([r["p95_ms"] for r in fp32], [r["ann_recall@100"] for r in fp32], marker="o", label="HNSW fp32")
        for r in fp32:
            axes[0].annotate(f"ef={r['efSearch']}", (r["p95_ms"], r["ann_recall@100"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    if binr:
        axes[0].plot([r["p95_ms"] for r in binr], [r["ann_recall@100"] for r in binr], marker="s", label="1-bit+int8")
        for r in binr:
            axes[0].annotate(f"ef={r['efSearch']}", (r["p95_ms"], r["ann_recall@100"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axes[0].set_xlabel("p95 latency (ms)")
    axes[0].set_ylabel("ANN Recall@100 (dev)")
    axes[0].set_title("efSearch: speed vs recall")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    seen_bytes: Dict[int, dict] = {}
    for r in vector_dev_rows:
        seen_bytes.setdefault(int(r["bytes_per_vec"]), r)
    comp = [seen_bytes[b] for b in sorted(seen_bytes)]
    axes[1].barh([r["method"] for r in comp], [r["ndcg@10"] for r in comp])
    axes[1].set_xlabel("NDCG@10 (dev)")
    axes[1].set_title("Compression: bytes/vec vs quality")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    p = figs_dir / "ef_and_compression.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    saved.append(str(p))

    # fig 3: stage p95 vs budget
    fig, ax = plt.subplots(figsize=(10, 4))
    stages = ["gateway", "understand", "search", "merge", "rerank", "final"]
    budgets = [config.STAGE_BUDGETS_MS[s] for s in stages]
    local = [latency_cold["per_stage_p95_ms"].get(s, 0.0) for s in stages]
    y = np.arange(len(stages))
    ax.barh(y - 0.18, budgets, 0.35, label="Design budget")
    ax.barh(y + 0.18, local, 0.35, label="Local cold-cache p95 (test)")
    ax.set_yticks(y)
    ax.set_yticklabels(stages)
    ax.set_xlabel("p95 (ms)")
    ax.set_title("Per-stage p95 vs 100 ms design budget")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = figs_dir / "stage_latency_vs_budget.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    saved.append(str(p))
    return saved


# ---------------------------------------------------------------------------
# main evaluation run
# ---------------------------------------------------------------------------

class _FailingEmbedder:
    model_name = "failing-embedder"

    def encode_query(self, text):
        raise RuntimeError("embedder down (acceptance probe)")


class _FailingReranker:
    model_name = "failing-reranker"

    def predict(self, pairs):
        raise RuntimeError("reranker down (acceptance probe)")


class _FailingCache:
    def get(self, key):
        raise RuntimeError("cache down (acceptance probe)")

    def set(self, key, value):
        raise RuntimeError("cache down (acceptance probe)")


def run_evaluation(
    device: str = "cpu",
    embed_model: str = config.EMBED_MODEL,
    truncate_dim: Optional[int] = None,
    prepared_dir: Path = config.PREPARED_DIR,
    artifacts_dir: Path = config.ARTIFACTS_FIQA,
    max_test_queries: Optional[int] = None,
    max_dev_queries: Optional[int] = None,
) -> dict:
    from vector_search import Embedder, VectorSearcher, embedding_cache_paths

    docs = load_jsonl(prepared_dir / "docs.jsonl")
    passages = load_jsonl(prepared_dir / "passages.jsonl")
    queries_list = load_jsonl(prepared_dir / "queries.jsonl")
    queries_by_id = {q["query_id"]: q["text"] for q in queries_list}
    qrels_dev_all = json.loads((prepared_dir / "qrels_dev.json").read_text(encoding="utf-8"))
    qrels_test_all = json.loads((prepared_dir / "qrels_test.json").read_text(encoding="utf-8"))
    qrels_dev = dict(list(qrels_dev_all.items())[:max_dev_queries]) if max_dev_queries else qrels_dev_all
    qrels_test = dict(list(qrels_test_all.items())[:max_test_queries]) if max_test_queries else qrels_test_all
    docs_by_id = {d["doc_id"]: d for d in docs}
    passages_by_id = {p["passage_id"]: p for p in passages}
    passages_by_doc_count: Dict[str, int] = {}
    for p in passages:
        passages_by_doc_count[p["doc_id"]] = passages_by_doc_count.get(p["doc_id"], 0) + 1

    bm25_payload = json.loads((artifacts_dir / "bm25_results.json").read_text(encoding="utf-8"))
    vector_payload = json.loads((artifacts_dir / "vector_results.json").read_text(encoding="utf-8"))
    manifest = json.loads((artifacts_dir / "index_manifest.json").read_text(encoding="utf-8"))

    print("Building BM25 searcher ...")
    bm25_searcher = BM25Searcher(docs)

    # ---- dev tuning ------------------------------------------------------
    print("Tuning BM25 variants on dev ...")
    dev_queries = [q for q in queries_list if q["query_id"] in qrels_dev]
    dev_bm25_rows, dev_bm25_outputs = evaluate_variants(bm25_searcher, dev_queries, qrels_dev)
    best_bm25_name = max(dev_bm25_rows, key=lambda r: r["ndcg@10"])["method"]
    bm25_weights = VARIANTS[best_bm25_name]
    bm25_dev_rankings, bm25_dev_scores = dev_bm25_outputs[best_bm25_name]
    print(f"  BM25 variant (dev): {best_bm25_name}")

    print("Loading vector index ...")
    p_path, q_path, _ = embedding_cache_paths(embed_model, truncate_dim, artifacts_dir)
    passage_embs = np.load(p_path)
    query_embs_all = np.load(q_path)
    all_query_ids = [q["query_id"] for q in queries_list]
    assert list(manifest["query_ids"]) == all_query_ids, "query embedding order mismatch with manifest"
    qid_row = {q: i for i, q in enumerate(all_query_ids)}
    vector_searcher = VectorSearcher.load(passage_embs, passages, artifacts_dir)

    selected_ef = int(vector_payload.get("selected_ef", config.BIN_DEFAULT_EF))

    def vector_dev_test(qrels):
        ids = [q for q in all_query_ids if q in qrels]
        embs = query_embs_all[[qid_row[q] for q in ids]]
        rankings: Dict[str, List[str]] = {}
        scores: Dict[str, Dict[str, float]] = {}
        best: Dict[str, Dict[str, str]] = {}
        for i, qid in enumerate(ids):
            r, s, b = vector_searcher.search_docs(embs[i], method="bin1_int8", ef=selected_ef)
            rankings[qid], scores[qid], best[qid] = r, s, b
        return rankings, scores, best

    print("Vector dev rankings (selected bin1_int8) ...")
    vec_dev_rankings, vec_dev_scores, vec_dev_best = vector_dev_test(qrels_dev)

    print("Tuning fusion on dev ...")
    fusion_rows_dev, fusion_outputs_dev = fuse_all(
        bm25_dev_rankings, bm25_dev_scores, vec_dev_rankings, vec_dev_scores, qrels_dev
    )
    best_fusion_name = max(fusion_rows_dev, key=lambda r: r["ndcg@10"])["method"]
    fusion_kind, fusion_alpha = fusion_choice(
        "rrf" if best_fusion_name == f"hybrid_rrf_k{config.RRF_K}" else best_fusion_name.replace("hybrid_", "")
    )
    print(f"  Fusion (dev): {best_fusion_name} kind={fusion_kind} alpha={fusion_alpha}")

    # rerank K selection on dev (true per-K inference)
    print("Loading reranker, sweeping K on dev ...")
    reranker = CrossEncoderReranker(device=device)
    fused_dev = fusion_outputs_dev["rrf" if fusion_kind == "rrf" else f"weighted_a{fusion_alpha}"]
    rerank_rows_dev, _ = rerank_sweep(
        reranker, queries_by_id, fused_dev, vec_dev_best, passages_by_id, docs_by_id, qrels_dev
    )
    chosen_k = choose_rerank_k(rerank_rows_dev)
    print(f"  Rerank K (dev): {chosen_k} (rows={[(r['rerank_k'], round(r['ndcg@10'], 4)) for r in rerank_rows_dev]})")

    print("Tuning filter-switch threshold ...")
    sample_idx = [qid_row[q] for q in list(qrels_dev)[:10]]
    threshold_info = tune_filter_switch_threshold(vector_searcher, query_embs_all[sample_idx])
    print(f"  threshold={threshold_info['threshold']}")

    # ---- single test evaluation -------------------------------------------
    print("Test evaluation (single pass, dev-tuned config) ...")
    test_queries = [q for q in queries_list if q["query_id"] in qrels_test]
    _, test_bm25_outputs = evaluate_variants(bm25_searcher, test_queries, qrels_test)
    bm25_test_rankings, bm25_test_scores = test_bm25_outputs[best_bm25_name]
    bm25_test_row = next(r for r in bm25_payload["test_summary_rows"] if r["method"] == best_bm25_name) \
        if "test_summary_rows" in bm25_payload else None
    if bm25_test_row is None or max_test_queries:
        bm25_test_row = {**compute_metrics(bm25_test_rankings, qrels_test)}

    vec_test_rankings, vec_test_scores, vec_test_best = vector_dev_test(qrels_test)
    fusion_rows_test, fusion_outputs_test = fuse_all(
        bm25_test_rankings, bm25_test_scores, vec_test_rankings, vec_test_scores, qrels_test
    )
    fused_test = fusion_outputs_test["rrf" if fusion_kind == "rrf" else f"weighted_a{fusion_alpha}"]

    print(f"Reranking test top-{chosen_k} (true per-K inference) ...")
    rerank_rows_test, rerank_outputs_test = rerank_sweep(
        reranker, queries_by_id, fused_test, vec_test_best, passages_by_id, docs_by_id, qrels_test,
        ks=[chosen_k],
    )
    final_test_rankings = rerank_outputs_test[chosen_k]

    def _row(rows, method):
        return next((r for r in rows if r["method"] == method), {})

    vec_test_rows = vector_payload.get("test_summary_rows", [])
    ablation_rows = [
        {"stage": "1. BM25 only", "method": best_bm25_name, **bm25_test_row},
        {"stage": "2a. Vector exact fp32", "method": "exact_flat_fp32",
         **_row(vec_test_rows, "exact_flat_fp32")},
        {"stage": "2b. Vector HNSW fp32", "method": "hnsw_fp32_default",
         **_row(vec_test_rows, f"hnsw_fp32_ef{config.FP32_DEFAULT_EF}")},
        {"stage": f"2c. Vector 1-bit+int8 ef{selected_ef}", "method": vector_payload.get("selected_method", ""),
         **_row(vec_test_rows, f"bin1_hnsw_int8_rescore_ef{selected_ef}")},
        {"stage": "3. Hybrid (fusion)", "method": best_fusion_name, **_row(fusion_rows_test, best_fusion_name)},
        {"stage": f"4. Hybrid + Rerank top-{chosen_k}", "method": f"hybrid_rerank_top{chosen_k}", **rerank_rows_test[0]},
    ]
    # note: fill any missing ablation metrics from freshly computed rankings
    fill = {
        "1. BM25 only": bm25_test_rankings,
        f"2c. Vector 1-bit+int8 ef{selected_ef}": vec_test_rankings,
        "3. Hybrid (fusion)": fused_test,
        f"4. Hybrid + Rerank top-{chosen_k}": final_test_rankings,
    }
    if max_test_queries:
        fill["2a. Vector exact fp32"] = vector_payload.get("exact_test_rankings", {})
        fill["2b. Vector HNSW fp32"] = vector_payload.get("hnsw_fp32_test_rankings", {})
    for row in ablation_rows:
        if "ndcg@10" not in row and row["stage"] in fill:
            sub = {q: fill[row["stage"]].get(q, []) for q in qrels_test}
            row.update(compute_metrics(sub, qrels_test))

    # ---- pipeline E2E latency (cold + warm) --------------------------------
    print("Building pipeline for E2E latency ...")
    embedder = Embedder(model_name=embed_model, device=device, truncate_dim=truncate_dim)
    # note: reuse the already-loaded ST model weights via query_emb cache?
    # encode_query loads lazily on first use (model download already cached)
    pipeline = SearchPipeline(
        docs, passages, bm25_searcher,
        vector_searcher=vector_searcher,
        embedder=embedder,
        reranker=reranker,
        rerank_k=chosen_k,
        vector_ef=selected_ef,
        fusion=fusion_kind,
        fusion_alpha=fusion_alpha,
        bm25_weights=bm25_weights,
        filter_switch_threshold=threshold_info["threshold"],
        embed_model_name=embed_model,
        rerank_model_name=config.RERANK_MODEL,
        manifest=manifest,
        expected_dim=int(manifest["dim"]),
    )
    all_groups = {"public", "team-a", "team-b"}
    test_query_texts = [(q, queries_by_id[q]) for q in qrels_test]

    # note: warm up model paths once, excluded from timing
    for qid, text in test_query_texts[:3]:
        pipeline.search(text, user_groups=all_groups)
    pipeline.cache.clear()

    def run_e2e(label):
        stage_times: Dict[str, List[float]] = {s: [] for s in ["gateway", "understand", "search", "merge", "rerank", "final", "total"]}
        rankings: Dict[str, List[str]] = {}
        cache_hits = 0
        t_start = time.perf_counter()
        for qid, text in test_query_texts:
            resp = pipeline.search(text, user_groups=all_groups)
            rankings[qid] = [r["doc_id"] for r in resp["results"]]
            cache_hits += int(resp["cache_hit"])
            for s in stage_times:
                stage_times[s].append(resp["stage_latency_ms"].get(s, 0.0))
        wall = time.perf_counter() - t_start
        per_stage = {s: latency_stats(v) for s, v in stage_times.items()}
        print(f"  {label}: {len(test_query_texts)} queries in {wall:.1f}s, cache_hits={cache_hits}, "
              f"total p95={per_stage['total']['p95_ms']:.1f}ms")
        return {"per_stage": per_stage, "per_stage_p95_ms": {s: per_stage[s]["p95_ms"] for s in per_stage},
                "wall_s": round(wall, 2), "num_queries": len(test_query_texts), "cache_hits": cache_hits}, rankings

    print("E2E cold-cache run ...")
    cold, _cold_rankings = run_e2e("cold")
    print("E2E warm-cache run ...")
    warm, _warm_rankings = run_e2e("warm")

    # ---- degraded-mode acceptance probes -------------------------------------
    degraded_ok = True
    probes = {}
    try:
        p = SearchPipeline(docs, passages, bm25_searcher, vector_searcher=vector_searcher,
                           embedder=_FailingEmbedder(), reranker=reranker, bm25_weights=bm25_weights)
        r = p.search(test_query_texts[0][1], user_groups=all_groups)
        probes["embedder_down"] = {"mode": r["mode"], "has_results": bool(r["results"])}
        degraded_ok &= bool(r["results"]) and r["mode"] == "bm25_only"
    except Exception as exc:  # pragma: no cover
        probes["embedder_down"] = {"error": str(exc)}
        degraded_ok = False
    try:
        p = SearchPipeline(docs, passages, bm25_searcher, vector_searcher=vector_searcher,
                           embedder=embedder, reranker=_FailingReranker(), bm25_weights=bm25_weights,
                           vector_ef=selected_ef)
        r = p.search(test_query_texts[0][1], user_groups=all_groups)
        probes["reranker_down"] = {"mode": r["mode"], "has_results": bool(r["results"])}
        degraded_ok &= bool(r["results"])
    except Exception as exc:  # pragma: no cover
        probes["reranker_down"] = {"error": str(exc)}
        degraded_ok = False
    try:
        p = SearchPipeline(docs, passages, bm25_searcher, vector_searcher=vector_searcher,
                           embedder=embedder, reranker=reranker, bm25_weights=bm25_weights,
                           vector_ef=selected_ef, cache=_FailingCache())
        r = p.search(test_query_texts[0][1], user_groups=all_groups)
        probes["cache_down"] = {"mode": r["mode"], "has_results": bool(r["results"]), "degraded": r["degraded"]}
        degraded_ok &= bool(r["results"])
    except Exception as exc:  # pragma: no cover
        probes["cache_down"] = {"error": str(exc)}
        degraded_ok = False

    # ---- slices, miss analysis, acceptance -------------------------------------
    slices = slice_ndcg(list(qrels_test), queries_by_id, bm25_test_rankings, final_test_rankings, qrels_test)
    slices["acl_restricted_user"] = acl_slice(final_test_rankings, docs_by_id, qrels_test)
    miss = miss_analysis(qrels_test, fused_test, final_test_rankings, docs_by_id, passages_by_doc_count)

    bm25_ndcg_test = float(bm25_test_row.get("ndcg@10", compute_metrics(bm25_test_rankings, qrels_test)["ndcg@10"]))
    final_ndcg_test = float(rerank_rows_test[0]["ndcg@10"])
    cold_p95 = float(cold["per_stage_p95_ms"]["total"])
    network_spare_note = "unmeasurable locally (no network hop in-process)"

    acceptance = {
        "cold_cache_e2e_p95_under_100ms": {
            "pass": bool(cold_p95 < config.TOTAL_BUDGET_MS),
            "cold_p95_ms": round(cold_p95, 2),
            "budget_ms": config.TOTAL_BUDGET_MS,
            "note": "expected FAIL on laptop CPU with cross-encoder reranking; reported honestly",
        },
        "test_ndcg_at_least_bm25_plus_margin": {
            "pass": bool(final_ndcg_test >= bm25_ndcg_test + config.NDCG_MARGIN),
            "final_ndcg@10": round(final_ndcg_test, 4),
            "bm25_ndcg@10": round(bm25_ndcg_test, 4),
            "margin_required": config.NDCG_MARGIN,
            "delta": round(final_ndcg_test - bm25_ndcg_test, 4),
        },
        "degraded_results_returned": {"pass": bool(degraded_ok), "probes": probes},
    }

    stage_budget_table = {}
    for stage, budget in config.STAGE_BUDGETS_MS.items():
        if stage == "network_spare":
            stage_budget_table[stage] = {"budget_p95_ms": budget, "local_p95_ms": None, "pass": None, "note": network_spare_note}
        else:
            local = float(cold["per_stage_p95_ms"].get(stage, 0.0))
            stage_budget_table[stage] = {"budget_p95_ms": budget, "local_p95_ms": round(local, 2), "pass": bool(local <= budget)}

    figs = save_plots(ablation_rows, vector_payload.get("dev_summary_rows", []), cold, artifacts_dir / "figs")

    summary = {
        "dataset": config.DATASET,
        "embed_model": embed_model,
        "truncate_dim": truncate_dim,
        "dim": int(manifest["dim"]),
        "test_queries_evaluated": len(qrels_test),
        "dev_queries_evaluated": len(qrels_dev),
        "acceptance": acceptance,
        "decisions": {
            "bm25_variant": best_bm25_name,
            "bm25_weights_title_exact_quote": list(bm25_weights),
            "fusion": fusion_kind,
            "fusion_alpha": fusion_alpha,
            "fusion_dev_rows": fusion_rows_dev,
            "vector_method": vector_payload.get("selected_method"),
            "vector_ef_binary": selected_ef,
            "vector_ef_fp32_default": config.FP32_DEFAULT_EF,
            "compression": "1-bit HNSW (RAM) + int8 rescoring (disk)",
            "rerank_k": chosen_k,
            "rerank_dev_rows": rerank_rows_dev,
            "rerank_test_rows": rerank_rows_test,
            "filter_switch_threshold": threshold_info,
            "open_decisions": [
                "Qwen3-Embedding-0.6B (512-d) untested in this demo (CPU default is all-MiniLM-L6-v2, 384-d)",
                "shard count undecided at 57.6k-doc scale (single-process demo)",
                "network_spare budget unmeasurable locally",
            ],
        },
        "ablation_test": ablation_rows,
        "component_benchmarks": {
            "bm25_build_s": bm25_payload.get("build_s"),
            "bm25_dev_variants": dev_bm25_rows,
            "embed_stats": vector_payload.get("embed_stats"),
            "vector_dev_rows": vector_payload.get("dev_summary_rows"),
            "vector_test_rows": vector_payload.get("test_summary_rows"),
        },
        "latency_cold_cache": cold,
        "latency_warm_cache": warm,
        "stage_budget_table": stage_budget_table,
        "slices_test_ndcg@10": slices,
        "miss_analysis": miss,
        "figs": figs,
        "notes": [
            "tuning on dev qrels only; test evaluated once with the locked config",
            "abortive CPU p95 miss is an expected, documented outcome (plan.md section 3)",
        ],
    }
    out_path = artifacts_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print("Acceptance:", json.dumps(acceptance, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--embed-model", default="minilm")
    parser.add_argument("--max-test-queries", type=int, default=None, help="smoke-test subset")
    parser.add_argument("--max-dev-queries", type=int, default=None, help="smoke-test subset")
    args = parser.parse_args()
    from vector_search import resolve_embed_model

    model, truncate = resolve_embed_model(args.embed_model)
    run_evaluation(
        device=args.device, embed_model=model, truncate_dim=truncate,
        max_test_queries=args.max_test_queries, max_dev_queries=args.max_dev_queries,
    )


if __name__ == "__main__":
    main()
