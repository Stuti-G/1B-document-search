# 1B Document Search

A minimal, not-to-scale prototype of the hybrid document search architecture proposed in [docs/Technical_design.md](docs/Technical_design.md) — combining **BM25 keyword search**, **1-bit HNSW + `int8` rescoring vector search**, **fusion (Weighted / RRF)**, and **cross-encoder reranking** — built and evaluated on **FiQA-2018** (57,598 cleaned docs, 500 dev / 648 test queries).

> **Note:** This repository does not target 1B-document scale and uses a **one-time batch load** (no Kafka, no live delta index, no multi-shard coordinator). It is intended for local prototyping and proving the core retrieval pipeline.

## Quick Start

```bash
# Run the interactive demo UI (defaults to --host 0.0.0.0 for WSL compatibility)
demo/.venv/bin/python demo/server.py --host 0.0.0.0 --port 8080 --device cuda
```

Wait ~15 seconds for `Full hybrid stack ready`, then open **http://localhost:8080**.  
See [demo/README.md](demo/README.md) for full setup, testing, and stage-by-stage commands.

## Headline Results (FiQA-2018 Test, Dev-Tuned)

| Stage | Method | Recall@100 | NDCG@10 | MRR@10 | p95 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 1. BM25 only | `body_only` (inverted index) | 0.4752 | 0.2169 | 0.2706 | 5.77 ms |
| 2a. Vector exact fp32 | `exact_flat_fp32` (1,536 B/vec) | 0.7058 | 0.3776 | 0.4538 | 23.53 ms |
| 2b. Vector HNSW fp32 | `hnsw_fp32_ef256` (1,536 B/vec) | 0.7024 | 0.3753 | 0.4512 | 4.15 ms |
| 2c. Vector 1-bit + int8 | `bin1_hnsw_int8_rescore_ef512` (48 B RAM + 388 B disk) | 0.6945 | 0.3771 | 0.4529 | 19.32 ms |
| 3. Hybrid (fusion) | `hybrid_weighted_a0.3` | 0.6961 | **0.3955** | **0.4721** | 0.16 ms |
| 4. Hybrid + Rerank top-20 | `hybrid_rerank_top20` | 0.6961 | 0.3823 | 0.4514 | 54.27 ms |

- **Quality lift:** Hybrid + rerank beats BM25 by **`+0.1654` NDCG@10 (+76.3%)**; weighted hybrid hits **`+82.3%`**.
- **Compression:** 1-bit HNSW shrinks vectors **32× in RAM** (`1,536 B → 48 B/vec`, index `132 MB → 24 MB`), and `int8` rescoring recovers **99.9%** of exact `fp32` NDCG@10.
- **Latency (honest check):** Cold-cache E2E p95 is `130.07 ms` on an RTX 4060 Laptop GPU vs the `100 ms` production target (dominated by cross-encoder reranking).
- **Resilience:** Embedder, reranker, and cache failures degrade gracefully while still returning results.

## Benchmarks & UI

### Evaluation Plots

![FiQA-2018 Ablation](docs/assets/ablation.png)

![HNSW Speed vs Recall and Compression](docs/assets/ef_and_compression.png)

![Per-stage p95 Latency vs 100 ms Design Budget](docs/assets/stage_latency_vs_budget.png)

### Interactive Demo UI

The demo includes a **Pinterest-inspired light-mode web UI** (`demo/ui/`) featuring multi-turn chat with grounded extractive citations, per-turn latency/funnel/overlap metrics, a masonry pin grid with live tombstone deletion checks, a Controls popover (mode, fusion, compression, ACL filters, failure simulation), and a Benchmarks drawer.

![Chat view with grounded answer, per-turn metrics, and masonry document cards](docs/assets/ui_chat.jpg)

![Benchmarks drawer showing FiQA-2018 ablation and HNSW speed-vs-recall](docs/assets/ui_benchmarks_top.jpg)

| Pipeline Controls | Benchmarks Details & Acceptance Report |
| :---: | :---: |
| ![Pipeline Controls popover](docs/assets/ui_controls.png) | ![Benchmarks drawer details, acceptance criteria, slices, and miss analysis](docs/assets/ui_benchmarks_details.png) |

## Documentation

- [Technical Design](docs/Technical_design.md)
- [Architecture Diagram](docs/arch_diagram.png)
- [Implementation Plan](plan.md)
- [Experiments (FiQA-2018 Notebooks)](experiments/README.md)
- [Demo App & UI (FiQA-2018)](demo/README.md)
