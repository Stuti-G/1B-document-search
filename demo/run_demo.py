"""Runner: prep -> bm25 -> vector -> pipeline smoke -> eval (T15).

Usage (from repo root):
    demo/.venv/bin/python demo/run_demo.py [--stages prep,bm25,vector,eval]
        [--device cpu] [--embed-model minilm] [--limit N] [--force-embed]
        [--max-dev-queries N] [--max-test-queries N]

note: each stage reuses manifest-checked cached artifacts, so re-runs are
cheap unless --force-embed is passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402


def stage_prep(args) -> None:
    from data_prep import prepare

    prepare(limit=args.limit)


def stage_bm25(args) -> None:
    from bm25_search import run_bm25

    run_bm25()


def stage_vector(args) -> None:
    from vector_search import resolve_embed_model, run_vector

    model, truncate = resolve_embed_model(args.embed_model)
    run_vector(embed_model=model, truncate_dim=truncate, device=args.device, force_embed=args.force_embed)


def stage_pipeline(args) -> None:
    """Smoke-run the real integrated pipeline on a few test queries."""
    import numpy as np

    from bm25_search import VARIANTS, BM25Searcher
    from data_prep import load_jsonl
    from pipeline import CrossEncoderReranker, SearchPipeline
    from vector_search import Embedder, VectorSearcher, embedding_cache_paths, resolve_embed_model

    model, truncate = resolve_embed_model(args.embed_model)
    docs = load_jsonl(config.PREPARED_DIR / "docs.jsonl")
    passages = load_jsonl(config.PREPARED_DIR / "passages.jsonl")
    queries = load_jsonl(config.PREPARED_DIR / "queries.jsonl")
    manifest = json.loads((config.ARTIFACTS_FIQA / "index_manifest.json").read_text(encoding="utf-8"))
    bm25_payload = json.loads((config.ARTIFACTS_FIQA / "bm25_results.json").read_text(encoding="utf-8"))
    vector_payload = json.loads((config.ARTIFACTS_FIQA / "vector_results.json").read_text(encoding="utf-8"))

    p_path, _, _ = embedding_cache_paths(model, truncate, config.ARTIFACTS_FIQA)
    passage_embs = np.load(p_path)
    searcher = VectorSearcher.load(passage_embs, passages, config.ARTIFACTS_FIQA)
    pipe = SearchPipeline(
        docs, passages, BM25Searcher(docs),
        vector_searcher=searcher,
        embedder=Embedder(model_name=model, device=args.device, truncate_dim=truncate),
        reranker=CrossEncoderReranker(device=args.device),
        vector_ef=int(vector_payload.get("selected_ef", config.BIN_DEFAULT_EF)),
        bm25_weights=VARIANTS.get(bm25_payload.get("best_method", "body_only"), (0.0, 0.0, 0.0)),
        embed_model_name=model,
        rerank_model_name=config.RERANK_MODEL,
        manifest=manifest,
        expected_dim=int(manifest["dim"]),
    )
    test_queries = [q for q in queries if q.get("split") == "test"][:3] or queries[:3]
    for q in test_queries:
        resp = pipe.search(q["text"], user_groups={"public", "team-a", "team-b"})
        print(f"\nQ: {q['text'][:120]}")
        print(f"  mode={resp['mode']} cache_hit={resp['cache_hit']} total_ms={resp['stage_latency_ms'].get('total')}")
        for r in resp["results"][:3]:
            print(f"  - {r['doc_id']} score={r['score']} :: {r['snippet'][:140]}")
        # note: second call must be a cache hit with identical top doc
        resp2 = pipe.search(q["text"], user_groups={"public", "team-a", "team-b"})
        assert resp2["cache_hit"] is True
        assert resp2["results"][0]["doc_id"] == resp["results"][0]["doc_id"]


def stage_eval(args) -> None:
    from evaluate import run_evaluation
    from vector_search import resolve_embed_model

    model, truncate = resolve_embed_model(args.embed_model)
    run_evaluation(
        device=args.device, embed_model=model, truncate_dim=truncate,
        max_test_queries=args.max_test_queries, max_dev_queries=args.max_dev_queries,
    )


STAGES = {
    "prep": stage_prep,
    "bm25": stage_bm25,
    "vector": stage_vector,
    "pipeline": stage_pipeline,
    "eval": stage_eval,
}
DEFAULT_ORDER = ["prep", "bm25", "vector", "pipeline", "eval"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", default=",".join(DEFAULT_ORDER),
                        help=f"comma-separated subset of {list(STAGES)} (default: all)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--embed-model", default="minilm", help="'minilm' (default), 'qwen3', or a HF model id")
    parser.add_argument("--limit", type=int, default=None, help="prep smoke-test: only N raw docs")
    parser.add_argument("--force-embed", action="store_true")
    parser.add_argument("--max-dev-queries", type=int, default=None, help="eval smoke-test subset")
    parser.add_argument("--max-test-queries", type=int, default=None, help="eval smoke-test subset")
    args = parser.parse_args()

    requested = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in requested if s not in STAGES]
    if unknown:
        parser.error(f"unknown stages: {unknown}; valid: {list(STAGES)}")
    # note: always execute in pipeline order regardless of flag order
    for name in DEFAULT_ORDER:
        if name in requested:
            print(f"\n=== Stage: {name} ===")
            STAGES[name](args)
    print("\nDone. See demo/artifacts/fiqa/summary.json for the acceptance report.")


if __name__ == "__main__":
    main()
