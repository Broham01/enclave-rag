"""Section-aware document loader and overlapping chunker for Enclave RAG.

Splits Markdown SOP/STIG documents by `##` section headings first so every
chunk retains its exact section title for verifiable citations, and assigns
deterministic UUID5 chunk IDs so re-ingestion is 100% idempotent (no duplicates).
"""

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from enclave_rag.schemas import ClassificationLevel

VALID_CLASSIFICATIONS: set[str] = {"UNCLASS", "CUI", "RESTRICTED"}
CHUNK_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    classification: ClassificationLevel
    text: str
    chunk_index: int


def parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    """Extract simple `key: value` metadata between leading `---` markers."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw_text, flags=re.DOTALL)
    if not match:
        return {}, raw_text.strip()

    meta_block, body = match.group(1), match.group(2).strip()
    meta: dict[str, str] = {}
    for line in meta_block.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, body


def split_into_sections(body: str) -> list[tuple[str, str]]:
    """Split Markdown body into `(section_heading, section_text)` pairs."""
    sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    buffer: list[str] = []

    for line in body.splitlines():
        if line.startswith("## "):
            text = "\n".join(buffer).strip()
            if text:
                sections.append((current_heading, text))
            current_heading = line[3:].strip()
            buffer = []
        else:
            buffer.append(line)

    trailing = "\n".join(buffer).strip()
    if trailing:
        sections.append((current_heading, trailing))
    return sections


def chunk_words(text: str, *, chunk_size: int = 120, overlap: int = 25) -> list[str]:
    """Slice text into overlapping word windows so context isn't cut cleanly in half."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if window:
            chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def build_chunk_id(doc_id: str, section: str, chunk_index: int) -> str:
    """Deterministic UUID5 so re-ingesting a document updates in place without duplicates."""
    return str(uuid.uuid5(CHUNK_NAMESPACE, f"{doc_id}::{section}::{chunk_index}"))


def load_markdown_file(
    path: Path,
    *,
    chunk_size: int = 120,
    overlap: int = 25,
) -> list[DocumentChunk]:
    """Parse one Markdown file into metadata-tagged `DocumentChunk` records."""
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)

    doc_id = meta.get("doc_id", path.stem.upper())
    title = meta.get("title", path.stem.replace("_", " ").title())
    raw_cls = meta.get("classification", "UNCLASS").upper()
    if raw_cls not in VALID_CLASSIFICATIONS:
        raise ValueError(f"Invalid classification '{raw_cls}' in {path.name}")
    classification: ClassificationLevel = raw_cls  # type: ignore[assignment]

    results: list[DocumentChunk] = []
    for section_name, section_body in split_into_sections(body):
        for idx, piece in enumerate(
            chunk_words(section_body, chunk_size=chunk_size, overlap=overlap)
        ):
            results.append(
                DocumentChunk(
                    chunk_id=build_chunk_id(doc_id, section_name, idx),
                    doc_id=doc_id,
                    title=title,
                    section=section_name,
                    classification=classification,
                    text=piece,
                    chunk_index=idx,
                )
            )
    return results


def load_directory(
    docs_dir: Path,
    *,
    chunk_size: int = 120,
    overlap: int = 25,
) -> list[DocumentChunk]:
    """Load and chunk all `.md` files in sorted order from `docs_dir`."""
    chunks: list[DocumentChunk] = []
    for md_path in sorted(docs_dir.glob("*.md")):
        chunks.extend(load_markdown_file(md_path, chunk_size=chunk_size, overlap=overlap))
    return chunks
