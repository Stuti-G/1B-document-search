"""Unit tests for paragraph-aware chunking + language heuristic (T5)."""

from data_prep import chunk_document, detect_language, split_paragraphs


def _doc(text="", title=""):
    return {"doc_id": "d1", "title": title, "text": text, "acl": ["public"], "lang": "en"}


def test_paragraphs_packed_and_overlap_carried():
    p1 = " ".join(["alpha"] * 100)
    p2 = " ".join(["beta"] * 100)
    # 100 + 100 > 180, so p2 starts a new chunk carrying 30 alpha words
    passages = chunk_document(_doc(), [p1, p2], max_words=180, overlap=30)
    assert len(passages) == 2
    assert passages[1]["text"].startswith(" ".join(["alpha"] * 30))
    assert passages[1]["text"].count("beta") == 100


def test_small_paragraphs_share_one_chunk():
    passages = chunk_document(_doc(), ["one two", "three four"], max_words=180, overlap=30)
    assert len(passages) == 1
    assert passages[0]["text"] == "one two three four"


def test_long_paragraph_split_into_overlapping_windows():
    para = " ".join(f"w{i}" for i in range(400))
    passages = chunk_document(_doc(), [para], max_words=180, overlap=30)
    # windows start at 0, 150, 300 -> 3 chunks
    assert len(passages) == 3
    assert passages[1]["text"].split()[0] == "w150"


def test_title_prepended_when_present():
    passages = chunk_document(_doc(title="My Title"), ["body text"], max_words=180, overlap=30)
    assert passages[0]["text"] == "My Title. body text"


def test_split_paragraphs_uses_blank_lines():
    assert split_paragraphs("first para\n\nsecond   para\n") == ["first para", "second para"]


def test_detect_language_heuristic():
    assert detect_language("the market is up and the index is rising for investors") == "en"
    assert detect_language("") == "empty"
    assert detect_language("这是中文文本用于测试语言检测功能是否正常工作") == "other"
