"""Reproducible medical PDF ingestion utility for extending the ChromaDB knowledge base."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from pypdf import PdfReader

from baymax.config import Settings, get_settings

logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    """Split text into overlapping character chunks preserving word boundaries where possible."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            space_idx = cleaned.rfind(" ", start, end)
            if space_idx > start + chunk_size // 2:
                end = space_idx
        chunks.append(cleaned[start:end].strip())
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def get_indexed_sources(settings: Settings | None = None) -> set[str]:
    """Return raw `source` filenames already present in `chroma.sqlite3`."""
    cfg = settings or get_settings()
    sqlite_path = cfg.chroma_sqlite_path
    if not sqlite_path.exists():
        return set()
    conn = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT DISTINCT string_value FROM embedding_metadata "
            "WHERE key='source' AND string_value IS NOT NULL"
        ).fetchall()
        return {str(r[0]) for r in rows if r[0]}
    finally:
        conn.close()


def ingest_pdf_files(
    pdf_paths: list[Path],
    settings: Settings | None = None,
    batch_size: int = 64,
    skip_existing: bool = True,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> dict[str, int]:
    """Stream-ingest selected PDFs into the existing ChromaDB collection with duplicate protection."""
    cfg = settings or get_settings()
    existing_sources = get_indexed_sources(cfg) if skip_existing else set()

    to_ingest: list[Path] = []
    counts: dict[str, int] = {}
    for pdf_path in pdf_paths:
        if not pdf_path.exists():
            logger.warning("Skipping missing PDF: %s", pdf_path)
            counts[pdf_path.name] = 0
            continue
        if skip_existing and pdf_path.name in existing_sources:
            logger.info("Skipping already-indexed PDF: %s", pdf_path.name)
            counts[pdf_path.name] = 0
            continue
        to_ingest.append(pdf_path)

    if not to_ingest:
        return counts

    # Suppress noisy CFF/Type1 font warnings from pypdf during bulk textbook ingestion
    logging.getLogger("pypdf").setLevel(logging.ERROR)

    embeddings = OllamaEmbeddings(
        model=cfg.embed_model,
        base_url=cfg.ollama_base_url,
    )
    vector_store = Chroma(
        collection_name=cfg.chroma_collection_name,
        persist_directory=str(cfg.chroma_db_dir),
        embedding_function=embeddings,
    )

    for pdf_path in to_ingest:
        reader = PdfReader(str(pdf_path))
        total_pages = len(reader.pages)
        batch: list[Document] = []
        added_for_book = 0

        for page_num, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                logger.debug("Page extraction error %s p.%s: %s", pdf_path.name, page_num, exc)
                continue
            for idx, chunk in enumerate(chunk_text(text)):
                batch.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": pdf_path.name,
                            "page": page_num,
                            "chunk": idx,
                        },
                    )
                )
                if len(batch) >= batch_size:
                    vector_store.add_documents(batch)
                    added_for_book += len(batch)
                    batch.clear()
                    if progress_callback:
                        progress_callback(pdf_path.name, page_num, total_pages)

        if batch:
            vector_store.add_documents(batch)
            added_for_book += len(batch)
            batch.clear()

        if progress_callback:
            progress_callback(pdf_path.name, total_pages, total_pages)
        counts[pdf_path.name] = added_for_book

    return counts


def ingest_pdf_directory(
    pdf_dir: Path,
    settings: Settings | None = None,
    batch_size: int = 64,
    skip_existing: bool = True,
) -> int:
    """Ingest all PDFs in pdf_dir into the configured ChromaDB collection."""
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        return 0
    counts = ingest_pdf_files(
        pdf_files,
        settings=settings,
        batch_size=batch_size,
        skip_existing=skip_existing,
    )
    return sum(counts.values())
