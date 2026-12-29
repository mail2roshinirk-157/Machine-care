"""Markdown document chunking with section tracking and sample labeling."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def split_markdown_into_chunks(
    text: str,
    doc_id: str,
    source_file: str,
    max_chars: int = 900,
    overlap_chars: int = 120,
    is_sample: bool = True,
) -> list[dict[str, Any]]:
    """Split a markdown document by headings and paragraph boundaries.

    Preserves the active section heading so every retrieved chunk carries a
    precise, human-readable citation.
    """
    sections: list[tuple[str, str]] = []
    current_section = "Introduction"
    buffer: list[str] = []

    for line in text.splitlines():
        heading_match = re.match(r"^(#{1,3})\s+(.*)$", line.strip())
        if heading_match:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((current_section, body))
            current_section = heading_match.group(2).strip()
            buffer = []
        else:
            buffer.append(line)

    tail = "\n".join(buffer).strip()
    if tail:
        sections.append((current_section, tail))

    chunks: list[dict[str, Any]] = []
    chunk_index = 0
    for section_title, body in sections:
        if len(body) <= max_chars:
            chunks.append(
                {
                    "doc_id": doc_id,
                    "source_file": source_file,
                    "section": section_title,
                    "chunk_index": chunk_index,
                    "content": f"[{section_title}]\n{body}",
                    "is_sample": is_sample,
                }
            )
            chunk_index += 1
            continue

        start = 0
        step = max(1, max_chars - overlap_chars)
        while start < len(body):
            piece = body[start : start + max_chars].strip()
            if piece:
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "source_file": source_file,
                        "section": section_title,
                        "chunk_index": chunk_index,
                        "content": f"[{section_title}]\n{piece}",
                        "is_sample": is_sample,
                    }
                )
                chunk_index += 1
            if start + max_chars >= len(body):
                break
            start += step

    return chunks


def load_docs_from_dir(docs_dir: Path = Path("data/docs")) -> list[dict[str, Any]]:
    """Load and chunk all markdown/text files inside docs_dir."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")
    all_chunks: list[dict[str, Any]] = []
    for path in sorted(docs_dir.iterdir()):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8")
        is_sample = path.name.lower().startswith("sample_") or "SAMPLE" in text[:400].upper()
        all_chunks.extend(
            split_markdown_into_chunks(
                text=text,
                doc_id=path.stem,
                source_file=path.name,
                is_sample=is_sample,
            )
        )
    return all_chunks
