# Plan: Modular FiQA-2018 Demo of the 1B Document Search Design

**File:** `plan.md`  
**Target location:** new top-level `demo/` directory (`demo/src/` package).  
**Reference:** `experiments/` (notebooks `01`–`05`, `metrics.py`, `experiments/README.md`) stays **untouched**.  
**Source of truth:** `docs/Technical_design.md`. Where a notebook differs from the design doc, the design doc wins and the deviation is recorded in §3.

**Current repo goals driving this plan:**
- Minimal, **not-to-scale** local demo to prove the core pipeline on a laptop.
- **FiQA-2018 only** (57,638 docs; 500 dev / 648 test queries with human qrels).
- **One-time batch ingestion** — no Kafka, no live delta index, no blue/green swaps.
- Pythonic inline comments using `# note:` / `# todo:` lowercase format.
- Keep root `README.md` as minimal as possible (add a single link line to `demo/`).

---

## 1. Review of Previous `plan.md` vs `docs/Technical_design.md`

### What was done extra (cut or deferred to fit current goals)

| Item in previous plan | Why it's extra right now | Action |
|---|---|---|
| Live delta index, `upsert()` re-embedding, blue/green atomic rebuild + corrupt-rebuild rejection (`T8`, `T21`) | Conflicts with explicit **one-time batch ingestion** (no Kafka) goal | **Cut** delta/rebuild; keep only a simple in-memory `tombstone_ids` set for the final-check demo |
| Multi-shard scatter-gather thread pool, shard deadlines, replica retries (`T17`, `T26`) | Over-engineered for 57.6k docs on one machine (`N_SHARDS=1` is the only meaningful local config) | **Cut** runtime shard/replica pool; document sharding & backup hedging as design-doc-only (§3) |
| Simulated auth + per-user rate limiter (`T15`) | Production gateway boilerplate that doesn't test retrieval quality | **Simplify** to a `user_groups` parameter + tiny LRU cache (~15 lines) |
| Open-loop concurrent load generator (`T27`) | Misleading on a laptop CPU running a cross-encoder (GIL/thread contention, not real peak traffic) | **Replace** with sequential cold-cache vs warm-cache E2E timing |
| 34 tasks + 6 phases + elaborate stub/fake suite (`T1`–`T34`) | Too heavy for a minimal assignment demo | **Streamline** to 16 focused tasks + small targeted unit tests |
| `plant.md` typo in header | File is `plan.md` | Fixed |

### What was missed from `docs/Technical_design.md` (added below)

| Design-doc requirement | Previous plan status | Fix in this plan |
|---|---|---|
| **Quoted phrases** alongside codes/names in exact-match field (*Key problems*) | T9/T10 checked only body code tokens | Task 6 adds quoted-phrase extraction/boost + slice check |
| **Negation sensitivity** trade-off of vector compression (*"Fine distinctions, such as 'not', can be lost"*) | Missing | Task 13 adds a negation-query slice check in miss analysis |
| **Long-document bias** trade-off of grouping passages by doc (*"May favour long documents"*) | Missing | Task 13 reports avg doc length of top-10 retrieved docs vs corpus avg |
| **Embedding model / vector size decision** in closing benchmark output | T29 listed `efSearch`/compression/fusion/K, omitted model/dim | Task 14 explicitly records `all-MiniLM-L6-v2` (384-d) vs untested `Qwen3-Embedding-0.6B` (512-d) |
| **Near-duplicate removal** nuance (*How documents get in* step 2) | Only SHA-256 exact dedup mentioned | Explicitly noted as simplification in §3 |
| **Repo conventions** (`# note:` / `# todo:` comments, minimal root `README.md`, existing `experiments/README.md`) | Omitted | Added to goals & Tasks 15–16 |

### What stays from the previous plan (genuine value over `experiments/`)

- **`dev` (500) vs `test` (648) holdout discipline** (*Hold some back* — avoids tuning on test qrels).
- **Single integrated online `search()` path** with cold-cache and warm-cache timing.
- **Filters applied during search** (BM25 score mask + vector exact-scan vs oversample switch).
- **Query-centered snippets** in top-10 results.
- **Graceful failure fallbacks** (embedder failure → BM25-only; reranker failure → merged order; cache failure → direct search).
- **Lightweight language detection**, **paragraph-aware chunking**, and **index manifest version check**.
- **Slice evaluation + cause-based miss analysis** (generation vs ranking vs filter vs long-doc/chunking).
- **Honest PASS/FAIL acceptance report** against the 100 ms budget + pre-registered NDCG margin.

---

## 2. Scope

- Delivers a clean local prototype covering **build-plan stages 1–2** of `docs/Technical_design.md`: component benchmarks + an integrated end-to-end prototype on full FiQA-2018 (57,638 docs, 500 dev / 648 test queries).
- Self-contained `demo/` package (`demo/src/`), reusing logic from `experiments/metrics.py` without modifying anything under `experiments/`.
- Torch installed from the CPU wheel index (`--index-url https://download.pytorch.org/whl/cpu`) to avoid large CUDA downloads.
- **Out of scope / explicit non-goals:** Kafka, live/delta ingestion, blue/green index swaps, multi-shard/replica orchestration, real auth/rate limiting, learned ranking, ColBERT, LLM query rewriting, open-loop load testing, MIRACL/MS MARCO, billion-scale benchmarks, live A/B testing, editing `experiments/`.

---

## 3. Known Deviations from `docs/Technical_design.md`

| Design doc | Demo reality | Handling |
|---|---|---|
| Multilingual corpus; `Qwen3-Embedding-0.6B` truncated to 512-d | FiQA-2018 is English-only; CPU default is `all-MiniLM-L6-v2` (384-d) | Config toggle kept for `Qwen3-Embedding-0.6B` + `TRUNCATE_DIM=512` + `prompt_name="query"`; README notes multilingual quality is **not proven** |
| Kafka collect; delta index; updates ≤ 5 min; blue/green swap | One-time static batch ingestion | Omitted per project goal; simple in-memory `tombstone_ids` set demonstrates final-check deletion filtering only |
| 64 replicated shards; backup requests on slow shard; 1-bit HNSW in RAM + int8 on NVMe | Single-machine process | No shard/replica thread pool; 1-bit/int8 tiering reproduced in-process (bytes/vec reported) |
| Exact + near-duplicate removal | SHA-256 exact dedup only | Noted in `data_prep.py` and `demo/README.md` |
| Title prepended to passages; separate title field | FiQA titles are empty; avg doc ~132 words (most docs = 1 passage) | Code paths kept as safe no-ops; exact-match field built over body code tokens + quoted-phrase check |
| p95 ≤ 100 ms incl. cache misses; 12 ms network/spare | Laptop CPU (MiniLM cross-encoder on 50 pairs will likely exceed 31 ms / 100 ms) | Honest PASS/FAIL report; `network_spare` marked unmeasurable locally |
| Human ratings or LLM-first ratings; live A/B tests | FiQA-2018 already provides human qrels | Live A/B out of scope (build-plan stage 4) |
| Scale 1M → 1B; realistic peak & 2× peak load | 57.6k docs, sequential cold/warm runs | Limits explicitly documented in `demo/README.md` |

---

## 4. Streamlined Task List (16 tasks)

### Phase 0 — Setup & Config

- [ ] **T1. Scaffold `demo/`** — Create `demo/{src,tests,data,artifacts}/`, `demo/.gitignore` (`data/`, `artifacts/`, `__pycache__/`, HF cache), and `demo/requirements.txt` (from `experiments/requirements.txt` minus `jupyter`). Install CPU `torch` wheel. Done when core imports succeed on CPU.
- [ ] **T2. `demo/src/config.py`** — Single constants module: `DATASET="fiqa"`, chunk `180/30`, `TITLE_BOOST=0.5`, `EXACT_BOOST=0.5`, `TOP_K=100`, `OVERSAMPLE_BINARY=400`, `EF_SWEEP=[16,32,64,128,256]`, `RRF_K=60`, `FUSION_ALPHAS=[0.3,0.5,0.7]`, `RERANK_K_SWEEP=[20,50,100]` (default `50`), filter-switch threshold, stage budgets (`gateway:3, understand:12, search:35, merge:3, rerank:31, final:4, network_spare:12`), pre-registered NDCG margin (`0.02` absolute over BM25), paths.
- [ ] **T3. `demo/src/metrics.py` + `demo/tests/test_metrics.py`** — Port `experiments/metrics.py` (using `# note:` / `# todo:` comments) and add hand-computed unit tests (perfect/reversed/empty rankings, graded NDCG, RRF ties, ANN recall with `-1` sentinels). Done when `pytest demo/tests` passes.

### Phase 1 — One-Time Batch Ingestion & Prep

- [ ] **T4. `demo/src/data_prep.py`** — Download `fiqa.zip` (BEIR direct URL); load corpus, queries, `qrels/dev.tsv` (500 queries), and `qrels/test.tsv` (648 queries); collapse whitespace; drop empty docs; SHA-256 exact dedup; lightweight per-doc language detection (report distribution); synthetic ACL tags (`80% public`, `20% team-a|b`, seed `42`).
- [ ] **T5. Paragraph-aware chunking (in `data_prep.py`)** — Split on paragraph boundaries, pack up to 180 words with 30-word overlap, prepend title (no-op on FiQA, kept per design). Emit `data/fiqa/prepared/{docs,passages,queries}.jsonl`, `qrels_dev.json`, `qrels_test.json`, `meta.json`.

### Phase 2 — Offline Indexing (BM25 + Vector)

- [ ] **T6. `demo/src/bm25_search.py`** — Tokeniser `[a-z0-9]+`; build BM25 over (a) whole-doc `full_text`, (b) guarded `title` field (empty on FiQA), and (c) exact-match field over body code/alphanumeric tokens, plus quoted-phrase match boosting (`"..."` in query). Select best variant **on dev qrels only**. Save `artifacts/fiqa/bm25_results.json` and note FiQA's empty-title finding.
- [ ] **T7. `demo/src/vector_search.py` (embedder + manifest)** — Embedder wrapper (`all-MiniLM-L6-v2` default; `Qwen3-Embedding-0.6B` + `TRUNCATE_DIM=512` + `prompt_name="query"` toggle); L2-normalize; assert `dim % 8 == 0`; cache `.npy` by model/dim slug; log offline throughput (passages/sec) and single-query embed latency; save index manifest (`embed_model, dim, index_version, num_passages`) and reject incompatible reuse.
- [ ] **T8. Vector indexes & compression (in `vector_search.py`)** — Build `IndexFlatIP` (exact ground truth), `IndexHNSWFlat` (`efSearch` sweep), and 1-bit `IndexBinaryHNSW` + symmetric per-vector `int8` rescoring (oversample 400). Group passage hits by `doc_id` (best passage). Persist indexes + `int8` store. Select default variant **on dev qrels** (default `bin1_int8_ef128`). Save `artifacts/fiqa/vector_results.json` with bytes/vec (1536 / 48 / 48+384) and ANN Recall@100.

### Phase 3 — Integrated Online Query Pipeline

- [ ] **T9. `demo/src/pipeline.py` — `search(query, user_groups, filters=None, tombstone_ids=None)`** — Single end-to-end online path with per-stage timing:
  1. *Gateway & cache:* tidy/normalize query; minimal LRU cache keyed by `(norm_query, filters, frozenset(user_groups), index_version, embed_model, rerank_model)` storing doc IDs (final checks still run on cache hit); cache error bypasses cache.
  2. *Understand:* query language detect + single-query embed timed vs 12 ms budget; embedder error/timeout → `mode="bm25_only"`.
  3. *Search with in-search filtering:* BM25 masks disallowed docs before top-K; vector uses exact flat scan when allowed-set < switch threshold (tuned on dev), else HNSW oversample (×4) + filter.
  4. *Merge & group:* RRF (`k=60`), keep best passage per doc (weighted fusion kept as selectable comparison).
  5. *Rerank:* cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) over top-`K` (default 50) using best vector passage (fallback: truncated doc text); timed vs 31 ms budget; error/timeout → merged order.
  6. *Final checks & snippets:* always re-check ACL + `tombstone_ids`; return top 10 with `doc_id, title, snippet` (query-term-centered excerpt from best passage), scores, `cache_hit`, `mode`, and stage latencies.
- [ ] **T10. `demo/tests/test_pipeline.py`** — Tiny synthetic corpus with minimal deterministic stubs testing: cache hit/miss (incl. different `user_groups`), tombstone removal on cached query, in-search ACL filtering (no starvation), embedder-down → `bm25_only`, reranker-down → merged order, cache-error bypass, manifest mismatch rejection. Done when `pytest demo/tests` passes fast without downloads.

### Phase 4 — Evaluation, Slices & Acceptance Report

- [ ] **T11. `demo/src/eval.py` (dev tuning + single test report)** —
  - Tune fusion (`RRF` vs weighted `alpha ∈ [0.3, 0.5, 0.7]`), `efSearch`, and filter-switch threshold **on dev qrels only**.
  - Evaluate **once on test qrels** across ablation: BM25 only → Vector (exact / HNSW fp32 / 1-bit+int8) → Hybrid (RRF) → Hybrid + Rerank top-50.
  - Component benchmark table: BM25 build/query time, embed throughput + single-query embed p50/p95, HNSW `ef` ↔ ANN-recall curve, compression bytes/vec vs NDCG, rerank latency & NDCG for true per-K inference (`K = 20, 50, 100`). Save plots under `artifacts/fiqa/figs/`.
- [ ] **T12. End-to-end latency run (in `eval.py`)** — Run `pipeline.search()` sequentially over all 648 test queries **cold-cache** (and again **warm-cache**). Report per-stage and total p50/p95/p99 vs the 100 ms design budget table (`network_spare` 12 ms marked unmeasurable locally).
- [ ] **T13. Slice & miss analysis (in `eval.py`)** —
  - Slices (NDCG@10): short vs long queries, code/ticker/number/quoted-phrase queries, negation queries (e.g., `not`, `never`, `without`, `n't`), ACL-restricted user (`team-a` vs `public`), language slice marked N/A (FiQA is English-only).
  - Miss classification for low/zero-NDCG queries: *generation miss* (not in top-100) vs *ranking miss* (in top-100, absent top-10) vs *filter miss* (excluded by ACL/tombstone) vs *long-doc/chunking* (multi-passage doc), plus avg doc length of top-10 results vs corpus avg (long-doc bias check).
- [ ] **T14. Acceptance & decisions report (in `eval.py`)** — Write `artifacts/fiqa/summary.json` with honest PASS/FAIL for:
  - cold-cache E2E p95 < 100 ms (expected FAIL on CPU — documented, not hidden),
  - test NDCG@10 ≥ BM25 + pre-registered margin (`0.02`),
  - degraded results still returned under embedder/reranker/cache failures,
  - decisions table: chosen `efSearch`, compression (`1-bit+int8` vs `fp32`), fusion (`RRF` vs `alpha`), rerank `K`, filter-switch threshold, plus explicit open decisions (embedding model `Qwen3-Embedding-0.6B` untested without GPU; shard count undecided at this scale).

### Phase 5 — Runner, Docs & Verification

- [ ] **T15. `demo/run_demo.py` + `demo/README.md` + root `README.md`** —
  - `demo/run_demo.py` runs T4 → T14 in order with `--stages`, `--device`, and `--embed-model` flags, reusing manifest-checked cached artifacts.
  - `demo/README.md` documents setup, design-doc → module mapping, ablation/slice/latency results, acceptance PASS/FAIL, and limits of proof (§3).
  - Add one minimal link line for `demo/README.md` to root `README.md`.
- [ ] **T16. Clean-room verification** — Run `rm -rf demo/data demo/artifacts && python demo/run_demo.py`, run `pytest demo/tests`, confirm `experiments/` is untouched in `git status`, and sanity-check headline NDCG / ANN-recall numbers against `experiments/` notebook expectations.

---

## 5. Definition of Done

The demo is complete when T16 passes and `artifacts/fiqa/summary.json` is generated with honest PASS/FAIL results per criterion (a CPU p95 miss is an expected, documented outcome; an unmeasured claim is not).
