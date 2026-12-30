"""One-time batch ingestion & prep for FiQA-2018 (T4, T5).

note: batch load only -- no Kafka, no delta index, no blue/green swap
(see plan.md section 3 for the recorded deviations from the design doc).
Exact SHA-256 dedup only; near-duplicate removal is NOT implemented.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import config

WS_RE = re.compile(r"\s+")
PARA_SPLIT_RE = re.compile(r"\n\s*\n")
_EN_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was",
    "were", "for", "on", "with", "how", "what", "why", "should", "can",
}


def clean_text(text: str) -> str:
    return WS_RE.sub(" ", (text or "").strip())


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows: Sequence[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    if not path.exists():
        return qrels
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        # note: BEIR headers contain hyphens, so use positional access
        _ = header
        for row in reader:
            if len(row) < 3:
                continue
            qid, doc_id, score = str(row[0]), str(row[1]), int(row[2])
            qrels.setdefault(qid, {})[doc_id] = score
    return qrels


def detect_language(text: str) -> str:
    """Lightweight heuristic language tag (no extra dependency).

    note: this is descriptive only -- FiQA is English, but the design doc's
    multilingual requirement is not proven by this demo (plan.md section 3).
    """
    sample = (text or "")[:4000]
    if not sample.strip():
        return "empty"
    letters = [c for c in sample if c.isalpha()]
    if not letters:
        return "empty"
    ascii_frac = sum(c.isascii() for c in letters) / len(letters)
    tokens = set(re.findall(r"[a-z]+", sample.lower()))
    if len(tokens & _EN_STOPWORDS) >= 2 and ascii_frac > 0.9:
        return "en"
    if ascii_frac < 0.85:
        return "other"
    return "en?" if tokens & _EN_STOPWORDS else "unknown"


def split_paragraphs(raw_text: str) -> List[str]:
    """Split raw text on paragraph boundaries BEFORE whitespace collapse.

    note: collapsing whitespace first would destroy the boundaries the
    design doc asks us to chunk along.
    """
    parts = PARA_SPLIT_RE.split(raw_text or "")
    cleaned = [clean_text(p) for p in parts]
    return [p for p in cleaned if p]


def chunk_document(
    doc: dict,
    paragraphs: Optional[Sequence[str]] = None,
    max_words: int = config.CHUNK_WORDS,
    overlap: int = config.CHUNK_OVERLAP,
) -> List[dict]:
    """Paragraph-aware packing: pack paragraphs up to max_words, split very
    long paragraphs into overlapping word windows (design doc: split along
    headings/paragraphs, prepend title, 30-word overlap carried over)."""
    title = doc.get("title", "")
    if paragraphs is None:
        paragraphs = split_paragraphs(doc.get("text", "")) or [doc.get("text", "")]
    prefix = f"{title}. " if title else ""

    chunks: List[str] = []
    buf: List[str] = []

    def flush() -> None:
        if buf:
            chunks.append(" ".join(buf))

    for para in paragraphs:
        words = para.split()
        if not words:
            continue
        if len(words) > max_words:
            # note: long paragraph -> flush buffer, then overlapping windows
            flush()
            buf = []
            step = max(1, max_words - overlap)
            for start in range(0, len(words), step):
                piece = words[start : start + max_words]
                if piece:
                    chunks.append(" ".join(piece))
                if start + max_words >= len(words):
                    break
            continue
        if buf and len(buf) + len(words) > max_words:
            chunks.append(" ".join(buf))
            # note: carry the trailing overlap words into the next chunk
            buf = buf[-overlap:] if overlap > 0 else []
            if buf and len(buf) + len(words) > max_words:
                buf = []
        buf.extend(words)
    flush()

    if not chunks:
        chunks = [title] if title else [""]

    return [
        {
            "passage_id": f"{doc['doc_id']}::{i}",
            "doc_id": doc["doc_id"],
            "title": title,
            "text": f"{prefix}{piece}".strip(),
            "acl": list(doc.get("acl", ["public"])),
            "lang": doc.get("lang", "en"),
        }
        for i, piece in enumerate(chunks)
    ]


def ensure_dataset(data_dir: Path = config.DATA_DIR) -> Path:
    raw_dir = data_dir / config.DATASET
    if (raw_dir / "corpus.jsonl").exists():
        return raw_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / f"{config.DATASET}.zip"
    if not zip_path.exists():
        print(f"Downloading {config.RAW_ZIP_URL} ...")
        urllib.request.urlretrieve(config.RAW_ZIP_URL, zip_path)
    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            target = (data_dir / member).resolve()
            if not str(target).startswith(str(data_dir.resolve())):
                raise ValueError(f"unsafe zip member: {member}")
        zf.extractall(data_dir)
    print("Files:", sorted(p.name for p in raw_dir.iterdir()))
    return raw_dir


def prepare(limit: Optional[int] = None, data_dir: Path = config.DATA_DIR) -> dict:
    """Download (once), clean, dedup, ACL-tag, and chunk FiQA.

    Emits data/fiqa/prepared/{docs,passages,queries}.jsonl,
    qrels_dev.json, qrels_test.json, meta.json. Returns the meta dict.
    """
    raw_dir = ensure_dataset(data_dir)
    prepared_dir = data_dir / config.DATASET / "prepared"
    prepared_dir.mkdir(parents=True, exist_ok=True)

    raw_corpus = load_jsonl(raw_dir / "corpus.jsonl")
    raw_queries = load_jsonl(raw_dir / "queries.jsonl")
    qrels_dev = load_qrels(raw_dir / "qrels" / "dev.tsv")
    qrels_test = load_qrels(raw_dir / "qrels" / "test.tsv")
    print(
        f"Raw: {len(raw_corpus):,} docs, {len(raw_queries):,} queries, "
        f"dev qrels={len(qrels_dev):,} queries, test qrels={len(qrels_test):,} queries"
    )
    if not qrels_dev:
        print("note: no dev qrels found; dev tuning will fall back to test")

    # note: keep only queries with judgments; tag split for holdout discipline
    query_split: Dict[str, str] = {}
    for qid in qrels_dev:
        query_split[qid] = "dev"
    for qid in qrels_test:
        query_split[qid] = "test"  # test wins if an id somehow appears in both
    queries = [
        {
            "query_id": str(q["_id"]),
            "text": clean_text(q.get("text", "")),
            "split": query_split[str(q["_id"])],
        }
        for q in raw_queries
        if str(q["_id"]) in query_split
    ]

    rng = random.Random(config.SEED)
    docs: List[dict] = []
    paragraphs_by_doc: Dict[str, List[str]] = {}
    seen_hashes = set()
    duplicates_removed = 0
    empty_dropped = 0
    lang_counter: Counter = Counter()
    title_empty = 0
    corpus_iter = raw_corpus[:limit] if limit else raw_corpus

    for row in corpus_iter:
        doc_id = str(row["_id"])
        title = clean_text(row.get("title", ""))
        paragraphs = split_paragraphs(row.get("text", ""))
        body = " ".join(paragraphs)
        if not title and not body:
            empty_dropped += 1
            continue
        # note: exact dedup only; near-duplicate removal is a recorded
        # simplification vs the design doc (plan.md section 3)
        content_hash = hashlib.sha256(f"{title}\n{body}".lower().encode("utf-8")).hexdigest()
        if content_hash in seen_hashes:
            duplicates_removed += 1
            continue
        seen_hashes.add(content_hash)

        lang = detect_language(body)
        lang_counter[lang] += 1
        if not title:
            title_empty += 1
        # note: same draw order as notebook 01 keeps ACL tags reproducible
        if rng.random() < config.ACL_PUBLIC_FRAC:
            acl = ["public"]
        else:
            acl = [rng.choice(["team-a", "team-b"])]
        docs.append(
            {
                "doc_id": doc_id,
                "title": title,
                "text": body,
                "full_text": f"{title}. {body}".strip(". ").strip() if title else body,
                "lang": lang,
                "acl": acl,
                "deleted": False,
            }
        )
        paragraphs_by_doc[doc_id] = paragraphs

    passages: List[dict] = []
    for doc in docs:
        passages.extend(chunk_document(doc, paragraphs_by_doc[doc["doc_id"]]))

    word_lens = [len(d["text"].split()) for d in docs]
    avg_words = sum(word_lens) / len(word_lens) if word_lens else 0.0
    passages_per_doc = Counter(p["doc_id"] for p in passages)
    acl_counter = Counter(tuple(d["acl"]) for d in docs)

    save_jsonl(docs, prepared_dir / "docs.jsonl")
    save_jsonl(passages, prepared_dir / "passages.jsonl")
    save_jsonl(queries, prepared_dir / "queries.jsonl")
    with (prepared_dir / "qrels_dev.json").open("w", encoding="utf-8") as f:
        json.dump(qrels_dev, f)
    with (prepared_dir / "qrels_test.json").open("w", encoding="utf-8") as f:
        json.dump(qrels_test, f)

    meta = {
        "dataset": config.DATASET,
        "num_raw_docs": len(raw_corpus),
        "num_docs": len(docs),
        "num_passages": len(passages),
        "num_queries": len(queries),
        "num_dev_queries": len(qrels_dev),
        "num_test_queries": len(qrels_test),
        "chunk_words": config.CHUNK_WORDS,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "duplicates_removed": duplicates_removed,
        "empty_dropped": empty_dropped,
        "avg_doc_words": round(avg_words, 2),
        "avg_passages_per_doc": round(len(passages) / len(docs), 3) if docs else 0,
        "multi_passage_docs": sum(1 for c in passages_per_doc.values() if c > 1),
        "docs_with_multiple_paragraphs": sum(
            1 for ps in paragraphs_by_doc.values() if len(ps) > 1
        ),
        "empty_title_docs": title_empty,
        "lang_distribution": dict(lang_counter),
        "acl_distribution": {str(k): v for k, v in acl_counter.items()},
        "seed": config.SEED,
        "limit": limit,
        "notes": [
            "exact SHA-256 dedup only; near-duplicate removal not implemented",
            "titles are empty on FiQA, so title prepend/field are no-ops kept per design doc",
            "paragraph-aware chunking: paragraphs packed to 180 words, 30-word overlap carried over",
        ],
    }
    with (prepared_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Saved prepared dataset:", json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="smoke-test on N raw docs")
    args = parser.parse_args()
    prepare(limit=args.limit)


if __name__ == "__main__":
    main()
