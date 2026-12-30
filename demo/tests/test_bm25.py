"""Unit tests for BM25 tokenization, exact field, and ACL masking (T6)."""

import pytest

from bm25_search import _BM25Index, BM25Searcher, extract_exact_tokens, extract_quoted_phrases, tokenize


def test_bm25_index_matches_rank_bm25_formula():
    rank_bm25 = pytest.importorskip("rank_bm25")
    corpus = [
        "roth ira contribution limits",
        "margin buying stocks on credit",
        "roth ira contribution roth contribution",
        "the the the market market",
    ]
    token_lists = [tokenize(d) for d in corpus]
    mine = _BM25Index(token_lists)
    theirs = rank_bm25.BM25Okapi(token_lists)
    for query in (["roth", "ira"], ["the", "market"], ["missing"], ["roth", "roth"]):
        got = mine.get_scores(query)
        exp = theirs.get_scores(query)
        assert got == pytest.approx(exp, abs=1e-9)


def test_tokenize_preserves_codes_and_numbers():
    assert tokenize("AAPL rose 12.5% in Q3 2024!") == ["aapl", "rose", "12", "5", "in", "q3", "2024"]


def test_exact_tokens_keep_digit_codes_and_acronyms():
    toks = extract_exact_tokens("The FOMC raised rates; AAPL fell 3% to 12.5")
    assert "aapl" in toks and "fomc" in toks and "3" in toks and "12" in toks


def test_extract_quoted_phrases():
    assert extract_quoted_phrases('what is a "roth ira" account?') == ["roth ira"]
    assert extract_quoted_phrases("no quotes here") == []


DOCS = [
    {"doc_id": "d1", "title": "", "text": "roth ira contribution limits for 2024", "full_text": "roth ira contribution limits for 2024", "acl": ["public"]},
    {"doc_id": "d2", "title": "", "text": "buying stocks on margin basics", "full_text": "buying stocks on margin basics", "acl": ["public"]},
    {"doc_id": "d3", "title": "", "text": "roth ira secret team notes", "full_text": "roth ira secret team notes", "acl": ["team-a"]},
]


def test_acl_masking_applied_before_topk_no_starvation():
    searcher = BM25Searcher(DOCS)
    hits = searcher.search("roth ira", top_k=2, allowed_doc_ids={"d1", "d2"})
    hit_ids = [d for d, _ in hits]
    assert "d3" not in hit_ids
    # note: d2 (allowed, irrelevant) survives the mask instead of being
    # pushed out by disallowed d3 -- in-search filtering, not post-filter
    assert hit_ids == ["d1", "d2"]


def test_quoted_phrase_boost_ranks_verbatim_match_first():
    searcher = BM25Searcher(DOCS)
    hits = searcher.search('"roth ira" contribution', weights=(0.0, 0.0, 10.0))
    assert hits[0][0] == "d1"
