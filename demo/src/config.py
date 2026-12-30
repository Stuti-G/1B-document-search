"""Single constants module for the FiQA-2018 demo (T2).

note: every tunable / path used by the demo lives here so components stay
decoupled and decisions (efSearch, fusion, rerank K, ...) are auditable.
"""

from __future__ import annotations

from pathlib import Path

# note: paths are anchored to this file, not cwd, so demo/run_demo.py works
# from the repo root (the experiments notebooks assumed cwd==experiments/)
SRC_DIR = Path(__file__).resolve().parent
DEMO_ROOT = SRC_DIR.parent
DATA_DIR = DEMO_ROOT / "data"
ARTIFACTS_DIR = DEMO_ROOT / "artifacts"

DATASET = "fiqa"
DATASET_DIR = DATA_DIR / DATASET
PREPARED_DIR = DATASET_DIR / "prepared"
ARTIFACTS_FIQA = ARTIFACTS_DIR / DATASET
FIGS_DIR = ARTIFACTS_FIQA / "figs"

RAW_ZIP_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
)

SEED = 42
INDEX_VERSION = "fiqa-v1"

# note: chunking follows docs/Technical_design.md (short passages, title kept)
CHUNK_WORDS = 180
CHUNK_OVERLAP = 30

# note: synthetic ACL metadata (80% public) only demos permission filtering
ACL_PUBLIC_FRAC = 0.8

TOP_K = 100
PASSAGE_FETCH = 200  # note: extra passages so grouping still yields 100 docs
OVERSAMPLE_BINARY = 400

TITLE_BOOST = 0.5
EXACT_BOOST = 0.5
QUOTE_BOOST = 10.0  # note: bonus per quoted phrase found verbatim in a doc

# note: FAISS clamps efSearch to at least the fetch size k, so sweeps below
# PASSAGE_FETCH / OVERSAMPLE_BINARY would be meaningless duplicates.
# (Deviation from the draft plan's [16..256] / ef128: notebook 03 uses these.)
FP32_EF_SWEEP = [200, 256, 384, 512]
FP32_DEFAULT_EF = 256
BIN_EF_SWEEP = [400, 512, 768]
BIN_DEFAULT_EF = 512

RRF_K = 60
FUSION_ALPHAS = [0.3, 0.5, 0.7]

RERANK_K_SWEEP = [20, 50, 100]
DEFAULT_RERANK_K = 50

# note: placeholder until evaluate.py tunes it on dev qrels (T11)
FILTER_SWITCH_THRESHOLD = 5000

# note: per-stage p95 budgets from docs/Technical_design.md (sums to 100 ms)
STAGE_BUDGETS_MS = {
    "gateway": 3.0,
    "understand": 12.0,
    "search": 35.0,
    "merge": 3.0,
    "rerank": 31.0,
    "final": 4.0,
    "network_spare": 12.0,
}
TOTAL_BUDGET_MS = 100.0

# note: pre-registered before any test evaluation (avoid tuning on test)
NDCG_MARGIN = 0.02

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-d, CPU default
QWEN_EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"  # design-doc candidate (GPU)
QWEN_TRUNCATE_DIM = 512
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# note: vector method keys used across vector_search / pipeline / evaluate
VECTOR_METHODS = ("exact", "hnsw_fp32", "bin1_int8")
DEFAULT_VECTOR_METHOD = "bin1_int8"
