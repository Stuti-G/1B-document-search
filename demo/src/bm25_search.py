"""BM25 keyword search: body + guarded title + exact-match field (T6).

note: exact-match tokens (codes / numbers / tickers) and quoted phrases
follow docs/Technical_design.md ("Codes, names and quoted phrases get
blurred -> a separate exact-match field"). Variant selection uses dev
qrels only; test qrels are touched once, after selection, for reporting.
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
from metrics import compute_metrics, latency_stats


class _BM25Index:
    """BM25Okapi-equivalent scorer over an inverted index.

    note: rank_bm25's _calc_idf scans every doc for every vocabulary term
    (O(V x N) -- minutes at 57k docs), so we replicate its exact formula
    (k1=1.5, b=0.75, idf floor eps=0.25*avg_idf) over postings lists.
    Equivalence with rank_bm25 is covered in tests/test_bm25.py.
    """

    def __init__(self, token_lists: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self.corpus_size = len(token_lists)
        self.doc_len = np.array([len(t) for t in token_lists], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.corpus_size else 1.0
        if self.avgdl == 0:
            self.avgdl = 1.0
        postings: Dict[str, Tuple[List[int], List[int]]] = {}
        for doc_idx, tokens in enumerate(token_lists):
            for term, tf in _count(tokens).items():
                docs_tf = postings.setdefault(term, ([], []))
                docs_tf[0].append(doc_idx)
                docs_tf[1].append(tf)
        import math

        self._postings = {
            term: (np.asarray(docs, dtype=np.int64), np.asarray(tfs, dtype=np.float64))
            for term, (docs, tfs) in postings.items()
        }
        # note: same idf formula + negative-idf floor as rank_bm25 BM25Okapi
        raw_idf = {
            term: math.log(self.corpus_size - len(docs) + 0.5) - math.log(len(docs) + 0.5)
            for term, (docs, _) in self._postings.items()
        }
        avg_idf = (sum(raw_idf.values()) / len(raw_idf)) if raw_idf else 0.0
        floor = epsilon * avg_idf
        self.idf = {t: (floor if v < 0 else v) for t, v in raw_idf.items()}

    def get_scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float64)
        if self.corpus_size == 0:
            return scores
        for term in query_tokens:
            posting = self._postings.get(term)
            if posting is None:
                continue
            docs, tfs = posting
            idf = self.idf.get(term, 0.0)
            denom = tfs + self.k1 * (1.0 - self.b + self.b * self.doc_len[docs] / self.avgdl)
            scores[docs] += idf * (tfs * (self.k1 + 1.0) / denom)
        return scores


def _count(tokens: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    return counts

TOKEN_RE = re.compile(r"[a-z0-9]+")
DIGIT_TOKEN_RE = re.compile(r"[a-z0-9]*\d[a-z0-9]*")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,}\b")
QUOTED_RE = re.compile(r'"([^"]+)"')

# note: variant name -> (title_weight, exact_weight, quote_weight)
VARIANTS: Dict[str, Tuple[float, float, float]] = {
    "body_only": (0.0, 0.0, 0.0),
    "body_title": (config.TITLE_BOOST, 0.0, 0.0),
    "body_exact": (0.0, config.EXACT_BOOST, 0.0),
    "body_title_exact_quote": (config.TITLE_BOOST, config.EXACT_BOOST, config.QUOTE_BOOST),
}


def tokenize(text: str) -> List[str]:
    # note: regex preserves alphanumeric codes and numbers better than whitespace
    return TOKEN_RE.findall((text or "").lower())


def extract_exact_tokens(text: str) -> List[str]:
    """Codes/tickers/numbers/acronyms that BM25 body tokenization blurs."""
    lowered = (text or "").lower()
    tokens = DIGIT_TOKEN_RE.findall(lowered)
    tokens.extend(t.lower() for t in ACRONYM_RE.findall(text or ""))
    return tokens


def extract_quoted_phrases(query: str) -> List[str]:
    return [p.strip().lower() for p in QUOTED_RE.findall(query or "") if p.strip()]


class BM25Searcher:
    """Whole-doc BM25 plus optional title / exact fields, with ACL masking."""

    def __init__(self, docs: Sequence[dict]):
        self.docs = list(docs)
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.doc_index = {d: i for i, d in enumerate(self.doc_ids)}
        self._lower_full_texts = [(d.get("full_text") or d.get("text", "")).lower() for d in self.docs]

        t0 = time.perf_counter()
        body_tokens = [tokenize(d.get("full_text") or d.get("text", "")) for d in self.docs]
        title_tokens = [tokenize(d.get("title", "")) for d in self.docs]
        exact_tokens = [extract_exact_tokens(d.get("full_text") or d.get("text", "")) for d in self.docs]
        self.bm25_body = _BM25Index(body_tokens)
        # note: guard fields that are empty on FiQA (titles) instead of
        # building a degenerate index
        self.bm25_title = _BM25Index(title_tokens) if any(title_tokens) else None
        self.bm25_exact = _BM25Index(exact_tokens) if any(exact_tokens) else None
        self.build_s = time.perf_counter() - t0
        self.has_titles = self.bm25_title is not None
        self.docs_with_exact_tokens = sum(1 for t in exact_tokens if t)

    def get_scores(
        self,
        query: str,
        weights: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Combined BM25 scores over all docs for one query."""
        title_w, exact_w, quote_w = weights
        q_toks = tokenize(query)
        scores = np.asarray(self.bm25_body.get_scores(q_toks), dtype=np.float64)
        if title_w and self.bm25_title is not None:
            scores = scores + title_w * np.asarray(
                self.bm25_title.get_scores(q_toks), dtype=np.float64
            )
        if exact_w and self.bm25_exact is not None:
            scores = scores + exact_w * np.asarray(
                self.bm25_exact.get_scores(tokenize(query)), dtype=np.float64
            )
        if quote_w:
            phrases = extract_quoted_phrases(query)
            if phrases:
                # note: verbatim phrase presence is a strong exact signal,
                # added only when the query actually quotes something
                for idx, text in enumerate(self._lower_full_texts):
                    hits = sum(1 for p in phrases if p in text)
                    if hits:
                        scores[idx] += quote_w * hits
        return scores

    def search(
        self,
        query: str,
        top_k: int = config.TOP_K,
        allowed_doc_ids: Optional[set] = None,
        weights: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> List[Tuple[str, float]]:
        """Top-k (doc_id, score). Disallowed docs are masked BEFORE top-k,
        so ACL filtering can never starve results (in-search filtering)."""
        scores = self.get_scores(query, weights)
        if allowed_doc_ids is not None:
            mask = np.array([d not in allowed_doc_ids for d in self.doc_ids])
            scores = scores.copy()
            scores[mask] = -np.inf
        k = int(min(top_k, len(scores)))
        if k <= 0:
            return []
        if k < len(scores):
            top_idx = np.argpartition(scores, -k)[-k:]
        else:
            top_idx = np.arange(len(scores))
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [
            (self.doc_ids[i], float(scores[i]))
            for i in top_idx
            if np.isfinite(scores[i]) and scores[i] > -np.inf
        ]


def evaluate_variants(
    searcher: BM25Searcher,
    queries: Sequence[dict],
    qrels: Dict[str, Dict[str, int]],
    top_k: int = config.TOP_K,
) -> Tuple[List[dict], Dict[str, Tuple[Dict[str, List[str]], Dict[str, Dict[str, float]]]]]:
    """Run every BM25 variant; returns summary rows + {variant: (rankings, scores)}."""
    rows: List[dict] = []
    outputs: Dict[str, Tuple[Dict[str, List[str]], Dict[str, Dict[str, float]]]] = {}
    query_by_id = {q["query_id"]: q["text"] for q in queries}
    eval_queries = [q for q in queries if q["query_id"] in qrels]

    for name, weights in VARIANTS.items():
        rankings: Dict[str, List[str]] = {}
        scores_out: Dict[str, Dict[str, float]] = {}
        latencies: List[float] = []
        for q in eval_queries:
            qid = q["query_id"]
            t0 = time.perf_counter()
            hits = searcher.search(q["text"], top_k=top_k, weights=weights)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            rankings[qid] = [d for d, _ in hits]
            scores_out[qid] = {d: s for d, s in hits}
        _ = query_by_id
        rows.append(
            {
                "method": name,
                "title_weight": weights[0],
                "exact_weight": weights[1],
                "quote_weight": weights[2],
                **compute_metrics(rankings, qrels),
                **latency_stats(latencies),
            }
        )
        outputs[name] = (rankings, scores_out)
    return rows, outputs


def run_bm25(prepared_dir: Path = config.PREPARED_DIR, artifacts_dir: Path = config.ARTIFACTS_FIQA) -> dict:
    """Build BM25, select variant on DEV qrels, report once on test (T6)."""
    from data_prep import load_jsonl  # note: local import keeps module import light

    docs = load_jsonl(prepared_dir / "docs.jsonl")
    queries = load_jsonl(prepared_dir / "queries.jsonl")
    qrels_dev = json.loads((prepared_dir / "qrels_dev.json").read_text(encoding="utf-8"))
    qrels_test = json.loads((prepared_dir / "qrels_test.json").read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    searcher = BM25Searcher(docs)
    print(f"Built BM25 in {searcher.build_s:.2f}s | has_titles={searcher.has_titles} "
          f"| docs_with_exact_tokens={searcher.docs_with_exact_tokens:,}/{len(docs):,}")

    dev_queries = [q for q in queries if q["query_id"] in qrels_dev]
    test_queries = [q for q in queries if q["query_id"] in qrels_test]

    dev_rows, _ = evaluate_variants(searcher, dev_queries, qrels_dev)
    best_row = max(dev_rows, key=lambda r: r["ndcg@10"])
    best_name = best_row["method"]
    print(f"Dev-selected BM25 variant: {best_name} (dev NDCG@10={best_row['ndcg@10']:.4f})")

    # note: test qrels touched exactly once, after dev selection
    test_rows, outputs = evaluate_variants(searcher, test_queries, qrels_test)
    best_rankings, best_scores = outputs[best_name]
    best_test = next(r for r in test_rows if r["method"] == best_name)

    quoted_test = sum(1 for q in test_queries if extract_quoted_phrases(q["text"]))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_method": best_name,
        "selection": "dev qrels only (see dev_summary_rows)",
        "build_s": round(searcher.build_s, 3),
        "has_titles": searcher.has_titles,
        "docs_with_exact_tokens": searcher.docs_with_exact_tokens,
        "empty_title_note": "FiQA titles are empty, so the title field is a guarded no-op" if not searcher.has_titles else "titles present",
        "dev_summary_rows": dev_rows,
        "test_summary_rows": test_rows,
        "best_test_summary": best_test,
        "rankings": best_rankings,
        "scores": best_scores,
        "quoted_test_queries": quoted_test,
    }
    with (artifacts_dir / "bm25_results.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Saved {artifacts_dir / 'bm25_results.json'} in {time.perf_counter() - t0:.1f}s")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run_bm25()


if __name__ == "__main__":
    main()
