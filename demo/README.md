# FiQA-2018 Hybrid Search Demo (`demo/`)

A modular, not-to-scale local implementation of [Technical_design.md](../docs/Technical_design.md) on **FiQA-2018** (57,598 cleaned docs, 76,024 passages, 500 dev / 648 test queries), paired with a **Pinterest-inspired pure light-mode web UI** to chat with the pipeline and inspect live metrics.

> **Scope:** One-time batch ingestion only — no Kafka, no live delta index, no blue/green swaps, no multi-shard coordinator. See [plan.md](../plan.md) §3 for every recorded deviation from the full 1B design doc.

## Quick Start

1. **Install dependencies** (already installed if `demo/.venv/` exists):

   ```bash
   python3 -m venv demo/.venv
   demo/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
   demo/.venv/bin/pip install -r demo/requirements.txt
   ```

2. **Run the pipeline stages** (uses cached artifacts when present):

   ```bash
   # Use --device cuda if a GPU is available (much faster for vector + eval)
   demo/.venv/bin/python demo/run_demo.py --device cuda
   ```

   Or run individual stages:

   ```bash
   demo/.venv/bin/python demo/run_demo.py --stages prep,bm25
   demo/.venv/bin/python demo/run_demo.py --stages vector,pipeline --device cuda
   demo/.venv/bin/python demo/run_demo.py --stages eval --device cuda
   ```

3. **Run unit tests:**

   ```bash
   demo/.venv/bin/pytest demo/tests -v
   ```

4. **Launch the Pinterest-inspired Light-Mode UI:**

   ```bash
   demo/.venv/bin/python demo/server.py --host 0.0.0.0 --port 8080 --device cuda
   ```

   Then open `http://localhost:8080` (binding to `0.0.0.0` ensures Windows browsers can reach the server when running inside WSL). Add `--no-ml` to start instantly in live BM25 mode while still viewing the offline FiQA-2018 benchmarks.

## UI Features

- **Pure light mode** inspired by Pinterest (crisp white canvas, soft pill search bar, red primary actions, responsive masonry pin grid).
- **Conversational chat** with grounded extractive answers and clickable inline citations (`[1]`, `[2]`, `[3]`) plus short follow-up context expansion.
- **Per-turn metrics** shown after every chat answer:
  - End-to-end latency & segmented stage breakdown (`gateway`, `understand`, `search`, `merge`, `rerank`, `final`) vs the 100 ms design budget.
  - Candidate funnel (`57,598 docs` → `ACL allowed` → `BM25 + Vector` → `Fused` → `Reranked` → `Top N`).
  - Source overlap mix (`BM25 only` / `Vector only` / `Both`) and cross-encoder rank shifts (`↑` / `↓`).
  - Vector RAM footprint (`1,536 B → 48 B/vec`, **32× smaller** with 1-bit HNSW + int8 rescore).
  - Compact FiQA-2018 benchmark proof strip.
- **Interactive Controls popover:** switch retrieval mode, fusion (`Weighted α=0.3` vs `RRF k=60`), vector index (`1-bit+int8` / `HNSW fp32` / `Exact`), rerank depth (`20 / 50 / 100`), ACL user groups, and simulated failures (`embedder down`, `reranker down`, `cache down`).
- **Pin Detail Modal & Live Tombstones:** inspect full documents and highlighted best-matching passages, view exact per-stage scores, and mark any doc deleted to prove deletions take effect immediately even on a **cache hit**.
- **Benchmarks Drawer:** inline SVG charts of the real FiQA-2018 ablation, HNSW `efSearch` speed-vs-recall curve, compression trade-offs, and rerank `K` sweep (reads `demo/artifacts/fiqa/summary.json`, falling back to `experiments/artifacts/fiqa/`).

## Module Map (`demo/src/`)

| File | Design-doc stage |
| :--- | :--- |
| [`src/config.py`](src/config.py) | Central constants, stage budgets, pre-registered NDCG margin (`0.02`) |
| [`src/data_prep.py`](src/data_prep.py) | One-time batch download, dedup (SHA-256), heuristic lang tag, synthetic ACL, paragraph-aware chunking |
| [`src/bm25_search.py`](src/bm25_search.py) | Fast inverted-index BM25Okapi (`body`, guarded `title`, `exact` code tokens, quoted-phrase boost) with in-search ACL mask |
| [`src/vector_search.py`](src/vector_search.py) | Dense embedder + manifest check, `IndexFlatIP`, `IndexHNSWFlat`, and 1-bit `IndexBinaryHNSW` + `int8` rescoring |
| [`src/pipeline.py`](src/pipeline.py) | Integrated `SearchPipeline.search()` with LRU cache, in-search filter switch, fusion, reranking, fallbacks, snippets & per-result provenance trace |
| [`src/evaluate.py`](src/evaluate.py) | Dev-only tuning, single test ablation, cold/warm E2E latency, slices, cause-based miss analysis, acceptance report & plots |
| [`src/metrics.py`](src/metrics.py) | `Recall@k`, graded `NDCG@k`, `MRR@k`, `ANN Recall@k`, `rrf_fuse`, `weighted_fuse`, latency percentiles |
| [`server.py`](server.py) | Stdlib `ThreadingHTTPServer` serving `demo/ui/` and REST API (`/api/status`, `/api/benchmarks`, `/api/chat`, `/api/doc/<id>`, `/api/tombstone`, `/api/cache/clear`) |

## Known Limitations

- FiQA-2018 is **English-only** and has **empty titles** (57,598 / 57,598 docs), so the title field is a guarded no-op and multilingual quality (`Qwen3-Embedding-0.6B` at 512-d) is not proven here.
- Exact SHA-256 dedup only (no near-duplicate MinHash/SimHash).
- Single-machine process: 64-shard scatter-gather tail latency, NVMe random-read I/O, and live Kafka delta updates (< 5 min SLA) require larger-scale testing.
