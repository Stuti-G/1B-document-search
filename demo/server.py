"""Lightweight local HTTP server for the FiQA-2018 hybrid search demo UI.

Usage (from repo root):
    demo/.venv/bin/python demo/server.py [--port 8080] [--device cpu] [--embed-model minilm]

note: uses only the Python standard library HTTP server so no extra web
framework dependency is required. Loads the real demo SearchPipeline if
FAISS indexes exist under demo/artifacts/fiqa/; otherwise degrades cleanly
to live BM25 search while still serving real benchmark metrics from
experiments/artifacts/fiqa/.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import unquote, urlparse

SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402

import config  # noqa: E402
from bm25_search import VARIANTS, BM25Searcher  # noqa: E402
from data_prep import load_jsonl  # noqa: E402
from pipeline import CrossEncoderReranker, LRUCache, SearchPipeline  # noqa: E402

UI_DIR = Path(__file__).resolve().parent / "ui"
EXP_ARTIFACTS_FIQA = config.DEMO_ROOT.parent / "experiments" / "artifacts" / "fiqa"

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was",
    "were", "for", "on", "with", "how", "what", "why", "should", "can",
    "do", "does", "i", "my", "me", "we", "you", "your", "it", "this", "that",
    "from", "at", "by", "as", "be", "have", "has", "about", "into", "if",
}

SAMPLE_QUERIES = [
    "401k rollover tax implications",
    "index funds vs ETFs long term",
    "risks of short selling stocks",
    "how are capital gains taxed",
    "roth IRA contribution limits",
    "when to refinance a mortgage",
    "dividend investing for retirement",
    "inflation hedge investments",
]


class _DisabledEmbedder:
    model_name = "disabled-embedder"

    def encode_query(self, text: str):
        raise RuntimeError("embedder disabled by UI toggle")


class _DisabledReranker:
    model_name = "disabled-reranker"

    def predict(self, pairs):
        raise RuntimeError("reranker disabled by UI toggle")


class _DisabledCache:
    def get(self, key):
        raise RuntimeError("cache disabled by UI toggle")

    def set(self, key, value):
        raise RuntimeError("cache disabled by UI toggle")

    def clear(self):
        return None

    def __len__(self):
        return 0


def _tokenize_content(text: str) -> Set[str]:
    return {w for w in _WORD_RE.findall((text or "").lower()) if len(w) > 2 and w not in _STOPWORDS}


def build_grounded_answer(
    query: str,
    results: List[dict],
    mode: str,
    degraded: List[str],
    docs_by_id: Dict[str, dict],
) -> dict:
    """Deterministic extractive summary grounded in top retrieved passages.

    note: no external LLM call (keeps the demo self-contained, fast, and
    aligned with the design doc's non-goal of LLM query/answer generation).
    """
    if not results:
        return {
            "summary": "No accessible documents matched your query with the active filters or deletion marks.",
            "bullets": [],
            "citations": [],
        }

    q_terms = _tokenize_content(query)
    scored_sents: List[Tuple[float, int, str, str]] = []
    seen_texts: Set[str] = set()

    for idx, item in enumerate(results[:5], start=1):
        doc_id = item["doc_id"]
        raw = item.get("snippet", "")
        full = (docs_by_id.get(doc_id, {}).get("text") or raw)
        for s_idx, sent in enumerate(_SENT_SPLIT_RE.split(full.strip())):
            s = " ".join(sent.split())
            if len(s) < 40 or len(s) > 320:
                continue
            key = s.lower()[:80]
            if key in seen_texts:
                continue
            seen_texts.add(key)
            s_terms = _tokenize_content(s)
            overlap = len(q_terms & s_terms) / max(len(q_terms), 1)
            # note: prefer top-ranked documents while rewarding exact query coverage
            rank_bonus = 1.0 / (idx + 0.4)
            lead_bonus = 0.08 if s_idx == 0 else 0.0
            score = overlap * 1.4 + rank_bonus + lead_bonus
            scored_sents.append((score, idx, doc_id, s))

    scored_sents.sort(key=lambda x: x[0], reverse=True)
    picked: List[Tuple[int, str, str]] = []
    used_docs: Dict[str, int] = {}
    for _, rank, doc_id, sent in scored_sents:
        if used_docs.get(doc_id, 0) >= 1 and len(picked) < 3:
            continue
        picked.append((rank, doc_id, sent))
        used_docs[doc_id] = used_docs.get(doc_id, 0) + 1
        if len(picked) >= 3:
            break

    if not picked:
        top = results[0]
        picked = [(1, top["doc_id"], top["snippet"])]

    mode_label = {
        "hybrid_reranked": "hybrid retrieval + cross-encoder reranking",
        "hybrid_merged": "hybrid retrieval (merged without reranking)",
        "vector_only": "semantic vector search only",
        "bm25_only": "BM25 keyword search only",
    }.get(mode, mode)

    lead = f"Based on the top {len(results)} FiQA-2018 documents via {mode_label}"
    if degraded:
        lead += f" (degraded: {', '.join(degraded)})"
    lead += ":"

    citations = [
        {"ref": rank, "doc_id": doc_id, "text": sent}
        for rank, doc_id, sent in picked
    ]
    return {
        "summary": lead,
        "bullets": [f"{c['text']}" for c in citations],
        "citations": citations,
    }


def _rewrite_followup(query: str, history: List[dict]) -> Tuple[str, bool]:
    """Attach brief prior-user context for very short follow-up turns."""
    words = query.strip().split()
    if not history or len(words) > 5:
        return query, False
    last_user = None
    for msg in reversed(history):
        if msg.get("role") == "user" and msg.get("text", "").strip():
            last_user = msg["text"].strip()
            break
    if not last_user or last_user.lower() == query.strip().lower():
        return query, False
    # note: keep follow-up expansion lightweight & deterministic
    return f"{last_user} {query.strip()}", True


def load_benchmarks() -> dict:
    """Load real benchmark artifacts from demo/ or fall back to experiments/."""
    summary_path = config.ARTIFACTS_FIQA / "summary.json"
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        data["source"] = "demo/artifacts/fiqa/summary.json"
        return data

    # note: fall back cleanly to executed experiments/artifacts/fiqa/ outputs
    out: dict = {
        "dataset": config.DATASET,
        "source": "experiments/artifacts/fiqa",
        "available": False,
        "ablation": [],
        "vector_rows": [],
        "fusion_rows": [],
        "rerank_rows": [],
        "stage_budgets_ms": config.STAGE_BUDGETS_MS,
        "total_budget_ms": config.TOTAL_BUDGET_MS,
    }
    bm25_path = config.ARTIFACTS_FIQA / "bm25_results.json"
    if not bm25_path.exists():
        bm25_path = EXP_ARTIFACTS_FIQA / "bm25_results.json"
    exp_vec = EXP_ARTIFACTS_FIQA / "vector_results.json"
    exp_hyb = EXP_ARTIFACTS_FIQA / "hybrid_results.json"

    bm25_row = None
    if bm25_path.exists():
        b = json.loads(bm25_path.read_text(encoding="utf-8"))
        if "best_test_summary" in b:
            bm25_row = b["best_test_summary"]
            out["bm25_source"] = "demo/artifacts/fiqa/bm25_results.json (inverted index)"
        elif b.get("summary_rows"):
            bm25_row = next((r for r in b["summary_rows"] if r["method"] == b.get("best_method")), b["summary_rows"][0])
            out["bm25_source"] = "experiments/artifacts/fiqa/bm25_results.json"
        out["available"] = True

    vec_rows = []
    if exp_vec.exists():
        v = json.loads(exp_vec.read_text(encoding="utf-8"))
        vec_rows = v.get("summary_rows", [])
        out["embed_model"] = v.get("embed_model", config.EMBED_MODEL)
        out["dim"] = v.get("dim", 384)
        out["vector_rows"] = vec_rows
        out["available"] = True

    hyb = {}
    if exp_hyb.exists():
        hyb = json.loads(exp_hyb.read_text(encoding="utf-8"))
        out["fusion_rows"] = hyb.get("fusion_summary", [])
        out["rerank_rows"] = hyb.get("rerank_summary", [])
        out["reranker_model"] = hyb.get("reranker_model", config.RERANK_MODEL)
        out["available"] = True

    def _find(rows, prefix_or_exact):
        return next((r for r in rows if r.get("method") == prefix_or_exact), None)

    ablation = []
    if bm25_row:
        ablation.append({"stage": "BM25 only", **bm25_row})
    exact = _find(vec_rows, "exact_flat_fp32")
    if exact:
        ablation.append({"stage": "Vector (exact fp32)", **exact})
    hnsw = _find(vec_rows, "hnsw_fp32_ef256") or _find(vec_rows, "hnsw_fp32_ef200")
    if hnsw:
        ablation.append({"stage": "Vector (HNSW fp32)", **hnsw})
    bin_raw = _find(vec_rows, "bin1_hnsw_raw_ef512") or _find(vec_rows, "bin1_hnsw_raw_ef400")
    if bin_raw:
        ablation.append({"stage": "Vector (1-bit raw)", **bin_raw})
    bin_int8 = _find(vec_rows, "bin1_hnsw_int8_rescore_ef512") or _find(vec_rows, "bin1_hnsw_int8_rescore_ef400")
    if bin_int8:
        ablation.append({"stage": "Vector (1-bit + int8)", **bin_int8})
    rrf = _find(out["fusion_rows"], "hybrid_rrf_k60")
    if rrf:
        ablation.append({"stage": "Hybrid (RRF k=60)", **rrf})
    w03 = _find(out["fusion_rows"], "hybrid_weighted_a0.3")
    if w03:
        ablation.append({"stage": "Hybrid (Weighted α=0.3)", **w03})
    rr50 = _find(out["rerank_rows"], "hybrid_rrf_rerank_top50")
    if rr50:
        ablation.append({"stage": "Hybrid + Rerank top-50", **rr50})

    out["ablation"] = ablation
    return out


class DemoState:
    """Thread-safe container holding loaded indexes, cache, and tombstones."""

    def __init__(self, device: str = "cpu", embed_model: str = "minilm", no_ml: bool = False):
        self.lock = threading.Lock()
        self.tombstones: Set[str] = set()
        self.device = device
        self.no_ml = no_ml
        self.cache = LRUCache(maxsize=256)

        print("Loading prepared FiQA-2018 corpus ...")
        self.docs = load_jsonl(config.PREPARED_DIR / "docs.jsonl")
        self.passages = load_jsonl(config.PREPARED_DIR / "passages.jsonl")
        self.meta = json.loads((config.PREPARED_DIR / "meta.json").read_text(encoding="utf-8"))
        self.docs_by_id = {d["doc_id"]: d for d in self.docs}
        self.passages_by_doc: Dict[str, List[dict]] = {}
        for p in self.passages:
            self.passages_by_doc.setdefault(p["doc_id"], []).append(p)

        bm25_payload_path = config.ARTIFACTS_FIQA / "bm25_results.json"
        if bm25_payload_path.exists():
            bm25_payload = json.loads(bm25_payload_path.read_text(encoding="utf-8"))
            self.bm25_variant = bm25_payload.get("best_method", "body_only")
        else:
            self.bm25_variant = "body_only"
        self.bm25_weights = VARIANTS.get(self.bm25_variant, (0.0, 0.0, 0.0))

        print("Building inverted BM25 index ...")
        self.bm25 = BM25Searcher(self.docs)
        print(f"BM25 ready in {self.bm25.build_s:.2f}s ({len(self.docs):,} docs)")

        self.vector_searcher = None
        self.embedder = None
        self.reranker = None
        self.manifest = None
        self.embed_model_name = config.EMBED_MODEL
        self.vector_ef = config.BIN_DEFAULT_EF
        self.has_full_hybrid = False

        if not no_ml:
            self._try_load_vector_stack(embed_model)

        self.benchmarks = load_benchmarks()
        self.sample_queries = list(SAMPLE_QUERIES)

    def _try_load_vector_stack(self, embed_model: str) -> None:
        from vector_search import Embedder, VectorSearcher, embedding_cache_paths, resolve_embed_model

        model_id, truncate_dim = resolve_embed_model(embed_model)
        p_path, _, manifest_path = embedding_cache_paths(model_id, truncate_dim, config.ARTIFACTS_FIQA)
        hnsw_path = config.ARTIFACTS_FIQA / "hnsw_fp32.index"
        if not (p_path.exists() and manifest_path.exists() and hnsw_path.exists()):
            print(
                "note: FAISS vector index/embeddings not found in demo/artifacts/fiqa/ yet — "
                "starting UI in live BM25 mode with real offline benchmark metrics. "
                "Run `demo/.venv/bin/python demo/run_demo.py --stages vector` to enable live hybrid + rerank."
            )
            return

        print("Loading FAISS indexes + int8 vector store ...")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        passage_embs = np.load(p_path)
        self.vector_searcher = VectorSearcher.load(passage_embs, self.passages, config.ARTIFACTS_FIQA)
        self.embedder = Embedder(model_name=model_id, device=self.device, truncate_dim=truncate_dim)
        self.reranker = CrossEncoderReranker(device=self.device)
        self.manifest = manifest
        self.embed_model_name = model_id
        self.has_full_hybrid = True
        v_res = config.ARTIFACTS_FIQA / "vector_results.json"
        if v_res.exists():
            vp = json.loads(v_res.read_text(encoding="utf-8"))
            self.vector_ef = int(vp.get("selected_ef", config.BIN_DEFAULT_EF))
        print(f"Full hybrid stack ready ({model_id}, dim={manifest['dim']})")

    def build_pipeline(self, opts: dict) -> SearchPipeline:
        disable_embedder = bool(opts.get("disable_embedder", False))
        disable_reranker = bool(opts.get("disable_reranker", False))
        disable_cache = bool(opts.get("disable_cache", False))
        vector_method = opts.get("vector_method", config.DEFAULT_VECTOR_METHOD)
        if vector_method not in config.VECTOR_METHODS:
            vector_method = config.DEFAULT_VECTOR_METHOD
        fusion = opts.get("fusion", "weighted")
        if fusion not in ("rrf", "weighted"):
            fusion = "weighted"
        fusion_alpha = float(opts.get("fusion_alpha", 0.3))
        fusion_alpha = max(0.0, min(1.0, fusion_alpha))
        rerank_k = int(opts.get("rerank_k", config.DEFAULT_RERANK_K))
        rerank_k = max(1, min(100, rerank_k))
        search_mode = opts.get("search_mode", "hybrid_rerank")

        embedder = self.embedder
        reranker = self.reranker
        vector = self.vector_searcher

        if search_mode == "bm25_only":
            vector = None
            embedder = None
            reranker = None
        elif search_mode == "hybrid_only":
            reranker = None
        elif search_mode == "vector_only":
            # note: keep vector + embedder, skip reranker
            reranker = None

        if disable_embedder:
            embedder = _DisabledEmbedder()
        if disable_reranker:
            reranker = _DisabledReranker()

        ef = config.FP32_DEFAULT_EF if vector_method == "hnsw_fp32" else self.vector_ef
        return SearchPipeline(
            self.docs,
            self.passages,
            self.bm25,
            vector_searcher=vector,
            embedder=embedder,
            reranker=reranker,
            rerank_k=rerank_k,
            vector_method=vector_method,
            vector_ef=ef,
            fusion=fusion,
            fusion_alpha=fusion_alpha,
            bm25_weights=self.bm25_weights,
            cache=_DisabledCache() if disable_cache else self.cache,
            embed_model_name=self.embed_model_name if embedder is not None else "",
            rerank_model_name=config.RERANK_MODEL if reranker is not None else "",
        )

    def handle_chat(self, payload: dict) -> dict:
        raw_query = (payload.get("query") or "").strip()
        if not raw_query:
            return {"error": "Query cannot be empty."}

        history = payload.get("history") or []
        use_history = bool(payload.get("use_history", True))
        effective_query, used_followup = _rewrite_followup(raw_query, history) if use_history else (raw_query, False)

        raw_groups = payload.get("user_groups") or ["public", "team-a", "team-b"]
        user_groups = {str(g) for g in raw_groups if g} or {"public"}
        top_n = max(1, min(20, int(payload.get("top_n", 10))))

        with self.lock:
            tombstones = set(self.tombstones)
            pipe = self.build_pipeline(payload)
            resp = pipe.search(
                effective_query,
                user_groups=user_groups,
                tombstone_ids=tombstones,
                top_n=top_n,
            )

        # note: if user chose vector_only and we have hybrid loaded, clarify mode label
        if payload.get("search_mode") == "bm25_only":
            resp["mode"] = "bm25_only"

        answer = build_grounded_answer(raw_query, resp["results"], resp["mode"], resp["degraded"], self.docs_by_id)
        dim = int(self.manifest["dim"]) if self.manifest else 384
        compression = {
            "dim": dim,
            "fp32_bytes": dim * 4,
            "int8_bytes": dim + 4,
            "bin1_bytes": dim // 8,
            "ram_ratio": round((dim * 4) / (dim // 8), 1),
            "active_vector_method": (
                resp["metrics"]["funnel"]["vector_method"] if resp.get("metrics") else "none"
            ),
        }

        return {
            **resp,
            "display_query": raw_query,
            "effective_query": effective_query,
            "used_followup_context": used_followup,
            "answer": answer,
            "budgets_ms": config.STAGE_BUDGETS_MS,
            "total_budget_ms": config.TOTAL_BUDGET_MS,
            "compression": compression,
            "tombstones": sorted(tombstones),
            "cache_size": len(self.cache),
            "user_groups": sorted(user_groups),
            "has_full_hybrid": self.has_full_hybrid,
        }


def make_handler(state: DemoState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # note: keep server logs concise
            sys.stderr.write(f"[demo] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, obj: dict, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/status":
                self._send_json({
                    "dataset": config.DATASET,
                    "live_mode": "full_hybrid" if state.has_full_hybrid else "bm25_only",
                    "has_full_hybrid": state.has_full_hybrid,
                    "bm25_variant": state.bm25_variant,
                    "bm25_build_s": round(state.bm25.build_s, 2),
                    "embed_model": state.embed_model_name if state.has_full_hybrid else None,
                    "rerank_model": config.RERANK_MODEL if state.has_full_hybrid else None,
                    "num_docs": state.meta.get("num_docs", len(state.docs)),
                    "num_passages": state.meta.get("num_passages", len(state.passages)),
                    "num_dev_queries": state.meta.get("num_dev_queries", 0),
                    "num_test_queries": state.meta.get("num_test_queries", 0),
                    "empty_title_docs": state.meta.get("empty_title_docs", 0),
                    "avg_doc_words": state.meta.get("avg_doc_words", 0),
                    "tombstones": sorted(state.tombstones),
                    "cache_size": len(state.cache),
                    "sample_queries": state.sample_queries,
                })
                return

            if path == "/api/benchmarks":
                self._send_json(state.benchmarks)
                return

            if path.startswith("/api/doc/"):
                doc_id = unquote(path[len("/api/doc/"):])
                doc = state.docs_by_id.get(doc_id)
                if not doc:
                    self._send_json({"error": "Document not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                passages = state.passages_by_doc.get(doc_id, [])
                self._send_json({
                    "doc_id": doc_id,
                    "title": doc.get("title", ""),
                    "text": doc.get("text", ""),
                    "acl": doc.get("acl", ["public"]),
                    "lang": doc.get("lang", "en"),
                    "word_count": len((doc.get("text") or "").split()),
                    "passage_count": len(passages),
                    "passages": [{"passage_id": p["passage_id"], "text": p["text"]} for p in passages],
                    "deleted": doc_id in state.tombstones,
                })
                return

            # static UI files
            rel = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
            target = (UI_DIR / rel).resolve()
            if not str(target).startswith(str(UI_DIR.resolve())) or not target.is_file():
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(str(target))
            raw = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/chat":
                res = state.handle_chat(body)
                status = HTTPStatus.BAD_REQUEST if "error" in res else HTTPStatus.OK
                self._send_json(res, status=status)
                return

            if path == "/api/tombstone":
                action = body.get("action", "toggle")
                doc_id = str(body.get("doc_id", "")).strip()
                with state.lock:
                    if action == "clear":
                        state.tombstones.clear()
                    elif doc_id:
                        if action == "add" or (action == "toggle" and doc_id not in state.tombstones):
                            state.tombstones.add(doc_id)
                        elif action == "remove" or (action == "toggle" and doc_id in state.tombstones):
                            state.tombstones.discard(doc_id)
                    current = sorted(state.tombstones)
                self._send_json({"tombstones": current})
                return

            if path == "/api/cache/clear":
                with state.lock:
                    state.cache.clear()
                    size = len(state.cache)
                self._send_json({"cache_size": size})
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="bind address (0.0.0.0 works from Windows in WSL)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--embed-model", default="minilm")
    parser.add_argument("--no-ml", action="store_true", help="skip loading FAISS/torch models (fast BM25 UI mode)")
    args = parser.parse_args()

    state = DemoState(device=args.device, embed_model=args.embed_model, no_ml=args.no_ml)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"\nFiQA-2018 Hybrid Search Demo UI running at http://{args.host}:{args.port}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ...")
        server.server_close()


if __name__ == "__main__":
    main()
