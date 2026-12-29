"""Ingest markdown/text maintenance documents into Neon Postgres + pgvector.

Usage:
    python -m src.rag.ingest --docs-dir data/docs
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.api.config import get_settings
from src.api.db import Database
from src.rag.chunker import load_docs_from_dir
from src.rag.gemini_client import GeminiClient


def ingest_documents(docs_dir: Path = Path("data/docs"), batch_size: int = 16) -> int:
    settings = get_settings()
    db = Database(settings)
    gemini = GeminiClient(settings)

    db.init_schema()
    chunks = load_docs_from_dir(docs_dir)
    if not chunks:
        print(f"No .md or .txt files found in {docs_dir}")
        return 0

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c["content"] for c in batch]
        vectors = gemini.embed_texts(texts)
        for ch, vec in zip(batch, vectors):
            ch["embedding"] = vec
        db.upsert_document_chunks(batch)
        print(f"Ingested chunks {i + 1}..{i + len(batch)} of {len(chunks)}")

    print(f"Done. Upserted {len(chunks)} chunks into document_chunks.")
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk, embed, and upsert docs into pgvector.")
    parser.add_argument("--docs-dir", type=Path, default=Path("data/docs"))
    args = parser.parse_args()
    ingest_documents(args.docs_dir)


if __name__ == "__main__":
    main()
