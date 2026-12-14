"""Unit tests for section-aware document chunking and metadata parsing."""

from pathlib import Path

import pytest

from enclave_rag.ingest import build_chunk_id, chunk_words, load_directory, parse_frontmatter


def test_parse_frontmatter_extracts_metadata_and_body() -> None:
    raw = (
        "---\ndoc_id: DOC-1\ntitle: Test Policy\nclassification: CUI\n---\n\n"
        "## Intro\nHello world."
    )
    meta, body = parse_frontmatter(raw)
    assert meta["doc_id"] == "DOC-1"
    assert meta["title"] == "Test Policy"
    assert meta["classification"] == "CUI"
    assert body.startswith("## Intro")


def test_chunk_words_creates_overlapping_windows() -> None:
    words = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_words(words, chunk_size=10, overlap=3)
    assert len(chunks) == 4
    # End of chunk 0 overlaps with start of chunk 1
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]


def test_chunk_words_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_words("one two three", chunk_size=5, overlap=5)


def test_build_chunk_id_is_deterministic() -> None:
    id1 = build_chunk_id("SOP-CON-001", "Non-Root Execution", 0)
    id2 = build_chunk_id("SOP-CON-001", "Non-Root Execution", 0)
    id3 = build_chunk_id("SOP-CON-001", "Non-Root Execution", 1)
    assert id1 == id2
    assert id1 != id3


def test_load_directory_loads_all_three_clearance_tiers() -> None:
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
    chunks = load_directory(docs_dir)
    assert len(chunks) >= 9
    tiers = {c.classification for c in chunks}
    assert tiers == {"UNCLASS", "CUI", "RESTRICTED"}
    assert all(c.section and c.doc_id and c.text for c in chunks)
