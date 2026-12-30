# Experiments (FiQA-2018)

Step-by-step notebooks validating the hybrid search pipeline proposed in [Technical_design.md](../docs/Technical_design.md) and [arch_diagram.png](../docs/arch_diagram.png) on a single small benchmark: **FiQA-2018** (~57.6k financial QA documents, 648 test queries with human relevance judgments).

> **Scope note:** These experiments use a **one-time batch load** — Kafka and the live delta index are intentionally omitted since data is ingested only once.

## Why FiQA-2018?

- Comes from the **BEIR** benchmark (referenced in the design doc).
- Large enough (~57.6k docs) to observe meaningful HNSW and quantization behavior on a laptop.
- Heavy vocabulary mismatch between questions and financial posts, which clearly separates **BM25**, **dense vector search**, **hybrid fusion (RRF)**, and **cross-encoder reranking**.
- Includes human-labeled `qrels/test.tsv` so we can compute **Recall@100**, **NDCG@10**, and **MRR@10**.

## Setup & Steps to Run

1. Move into this directory and install dependencies:

   ```bash
   cd experiments
   pip install -r requirements.txt
   ```

2. Launch Jupyter from inside `experiments/` (notebooks expect relative paths `data/`, `artifacts/`, and `metrics.py`):

   ```bash
   jupyter lab
   ```

3. Run the notebooks **in order (`01` → `05`)**:
   - Each notebook writes outputs under `data/fiqa/` or `artifacts/fiqa/` (both git-ignored by [`.gitignore`](.gitignore)).
   - Subsequent notebooks load those saved files so you can re-run later stages (e.g., fusion or reranking) without re-embedding the corpus.

## Detailed Walkthrough of Each Experiment

### 01 — Batch Data Prep & Passage Chunking ([`01_data_prep_and_chunking.ipynb`](01_data_prep_and_chunking.ipynb))

**Maps to:** Offline ingestion (*Clean*, *Split*) without Kafka.

- Downloads `fiqa.zip` directly from the official BEIR host (avoids `beir`/`datasets` script version issues).
- Loads `corpus.jsonl`, `queries.jsonl`, and `qrels/test.tsv`, keeping only the **648 queries** that have test relevance judgments.
- Normalizes whitespace and removes exact duplicate `(title, text)` documents using a SHA-256 hash.
- Attaches synthetic `acl` tags (80% `public`, 20% `team-a` / `team-b`) strictly for the permission-filter demo in Notebook 04.
- Chunks each document into overlapping passages (`180` words, `30`-word overlap) with the **title prepended** to every passage so chunks retain context for dense embeddings.
- **Outputs:** `data/fiqa/prepared/{docs.jsonl, passages.jsonl, queries.jsonl, qrels.json, meta.json}`.

### 02 — BM25 Keyword Search Baseline ([`02_bm25_keyword_search.ipynb`](02_bm25_keyword_search.ipynb))

**Maps to:** Search shard *BM25 index (whole documents)* and *separate exact-match field*.

- Tokenizes with `[a-z0-9]+` so numbers, tickers, and alphanumeric codes stay intact.
- Builds a whole-document `BM25Okapi` index plus a separate title/exact-match BM25 field (guarded automatically when titles are empty), combining them with `TITLE_BOOST = 0.5`.
- Evaluates **Recall@100**, **NDCG@10**, **MRR@10**, and latency (**p50 / p95 / p99**) over all 648 test queries.
- Forwards the higher-NDCG@10 BM25 variant to hybrid fusion.
- **Outputs:** `artifacts/fiqa/bm25_results.json`.

### 03 — Vector Search: HNSW, 1-bit Compression & int8 Rescoring ([`03_vector_hnsw_and_quantization.ipynb`](03_vector_hnsw_and_quantization.ipynb))

**Maps to:** Offline *Embed* + shard *1-bit HNSW in RAM* and *NVMe store: int8 vectors*.

- Embeds **passages** (not whole documents) and caches `.npy` vectors to disk.
  - Default model: `sentence-transformers/all-MiniLM-L6-v2` (384-d, fast on CPU).
  - Design-doc toggle (commented in notebook): `Qwen/Qwen3-Embedding-0.6B` with Matryoshka truncation to `512`-d (recommended on GPU).
- L2-normalizes vectors so inner product equals cosine similarity, and groups passage hits back to `doc_id` by keeping each document's best passage.
- Compares three index designs against exact search ground truth:
  1. **Exact Flat (`IndexFlatIP`, float32)** — baseline for **ANN Recall@100**.
  2. **Float32 HNSW (`IndexHNSWFlat`)** — sweeps `efSearch` in `[200, 256, 384, 512]` (each `>= k=200` since FAISS clamps `ef = max(efSearch, k)`) to plot speed vs recall.
  3. **1-bit Binary HNSW + int8 rescoring** — packs sign bits (`IndexBinaryHNSW`, **32× smaller** in RAM), oversamples top `400` candidates via Hamming distance (sweeping `efSearch` in `[400, 512, 768]`), then rescores them with symmetric per-vector `int8` vectors.
- Plots the HNSW speed/recall curve and compression quality comparison.
- **Outputs:** `artifacts/fiqa/passage_embs_*.npy`, `query_embs_*.npy`, `vector_results.json`.

### 04 — Hybrid Search (RRF), Cross-Encoder Reranking & Final Checks ([`04_hybrid_rrf_and_reranking.ipynb`](04_hybrid_rrf_and_reranking.ipynb))

**Maps to:** Online stages *Fuse and group*, *Rerank top 50*, *Final checks*, and failure fallbacks.

- Fuses BM25 (doc-level) and Vector (doc-grouped, defaulting to `bin1_int8_ef512`) using **Reciprocal Rank Fusion** (`k = 60`).
- Compares RRF against normalized weighted linear fusion (`alpha` in `[0.3, 0.5, 0.7]`) to illustrate the score-scale trade-off noted in the design doc.
- Reranks candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`, using each doc's best matching passage from vector search (falling back to truncated doc text for BM25-only hits).
- Sweeps `K = 20, 50, 100` with separate per-`K` timing so you can weigh NDCG@10 gain against cross-encoder latency.
- Demonstrates final ACL filtering, simulated deletion tombstones, and graceful degradation when the embedder or reranker is unavailable.
- **Outputs:** `artifacts/fiqa/hybrid_results.json`.

### 05 — Evaluation, Latency Comparison & Miss Analysis ([`05_evaluation_and_benchmark.ipynb`](05_evaluation_and_benchmark.ipynb))

**Maps to:** *How I would evaluate quality* and *How I would benchmark the system*.

- Builds the end-to-end ablation table across:
  1. BM25 only
  2. Vector only (exact float32, HNSW float32, and 1-bit + int8 rescore)
  3. Hybrid (BM25 + Vector via RRF)
  4. Hybrid + Cross-Encoder Reranking (top 50)
- Prints relative **NDCG@10** lift over the BM25 baseline.
- Plots retrieval metrics side-by-side and compares single-machine **p95** stage timings against the 100 ms target budget from the design doc.
- Runs per-query win/loss analysis (top 5 biggest wins, top 5 regressions, and zero-NDCG@10 misses).
- Explicitly documents what this small-scale demo proves vs what still requires billion-scale benchmarking.

## Shared Files

| File | Purpose |
| :--- | :--- |
| [`metrics.py`](metrics.py) | Shared implementations of `Recall@k`, graded `NDCG@k`, `MRR@k`, per-query NDCG, `ANN Recall@k`, latency percentiles, and `rrf_fuse`. |
| [`requirements.txt`](requirements.txt) | Python dependencies (`faiss-cpu`, `rank-bm25`, `sentence-transformers`, `torch`, etc.). |
| [`.gitignore`](.gitignore) | Excludes downloaded datasets (`data/`), generated embeddings/JSON outputs (`artifacts/`), and notebook checkpoints. |

## Hardware Notes

- Notebooks `01`, `02`, `03` (default `all-MiniLM-L6-v2`), `04`, and `05` run on **CPU**; a GPU speeds up Notebooks `03` and `04` significantly.
- Switch `EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"` and `TRUNCATE_DIM = 512` in Notebook `03` when running on a GPU to test the design doc's primary embedding candidate.
