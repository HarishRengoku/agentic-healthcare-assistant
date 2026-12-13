"""Hybrid Medical Textbook RAG combining Dense ChromaDB Vector Search + Sparse SQLite FTS5 BM25 + RRF."""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from baymax.config import Settings, get_settings
from baymax.rag.query_expansion import expand_clinical_query
from baymax.schemas import TextbookCitation

logger = logging.getLogger(__name__)

TEXTBOOK_TITLE_MAP: dict[str, str] = {
    "Harrisons-Principles-of-Internal-Medicine-21st-Edition.pdf": "Harrison's Principles of Internal Medicine (21st Ed.)",
    "Kumar and Clarks's Clinical Medicine. 10th Edition.pdf": "Kumar & Clark's Clinical Medicine (10th Ed.)",
    "Macleod’sClinicalExamination.pdf": "Macleod's Clinical Examination",
    "Macleod'sClinicalExamination.pdf": "Macleod's Clinical Examination",
    "Mandell, Douglas, and Bennetts Principles and Practice of Infectious Diseases 2-Volume Set (Martin J. Blaser) (Z-Library).pdf": "Mandell, Douglas, & Bennett's Infectious Diseases",
    "Nelson-essentials-of-pediatrics.pdf": "Nelson Essentials of Pediatrics",
    "Robbins & Cotran Pathologic Basis of Disease (Robbins Pathology).pdf": "Robbins & Cotran Pathologic Basis of Disease",
    "goldman-cecil-medicine-26nbsped-9780323532662-9780323760188-9780323760195-9780323640336-9780323759984-9780323759991-2019909209_compress.pdf": "Goldman-Cecil Medicine (26th Ed.)",
    "the-washington-manual-of-medical-therapeutics-trungtamthuoc_compressed.pdf": "The Washington Manual of Medical Therapeutics",
    # Selective additions from Medical textbooks/ (v3.0)
    "2776.pdf": "Tintinalli's Emergency Medicine Manual",
    "Minor-Emergencies.pdf": "Minor Emergencies (3rd Ed.)",
    "Basic and Clinical Pharmacology, 14th Edition.pdf": "Katzung's Basic & Clinical Pharmacology (14th Ed.)",
    "RANG AND DALE S Pharmacology-JAMES M RITTER_ROD FLOWER_GRAEME HENDERSON_YOON KONG LOKE_DAVID MacEWAN_HUMPHREY P RANG-Elsevier Ltd-2020-9.pdf": "Rang & Dale's Pharmacology (9th Ed., 2020)",
    "dokumen.pub_localization-in-clinical-neurology-south-asian-edition-adapted-for-local-practices-and-conditions-seventh.pdf": "Brazis's Localization in Clinical Neurology (7th Ed., South Asian Ed.)",
    "Oxford.pdf": "Oxford Handbook of Clinical Medicine (10th Ed.)",
    "Marinos The ICU Book Print + Ebook with Updates (ICU Book Marino) ( PDFDrive ).pdf": "Marino's The ICU Book",
}

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "has", "had",
    "what", "when", "where", "which", "who", "how", "are", "was", "were", "been",
    "being", "patient", "symptoms", "symptom", "experience", "experiencing",
    "feel", "feeling", "pain", "days", "week", "weeks", "since", "about", "into",
    "your", "they", "them", "their", "she", "her", "his", "him", "you", "not",
    "but", "can", "could", "would", "should", "may", "might", "also", "very",
}


def normalize_book_title(raw_source: str) -> str:
    """Map raw PDF filenames to clean academic textbook titles."""
    if not raw_source:
        return "Medical Textbook"
    name = Path(raw_source).name
    if name in TEXTBOOK_TITLE_MAP:
        return TEXTBOOK_TITLE_MAP[name]
    lower = name.lower()
    if "harrison" in lower:
        return "Harrison's Principles of Internal Medicine (21st Ed.)"
    if "kumar" in lower:
        return "Kumar & Clark's Clinical Medicine (10th Ed.)"
    if "macleod" in lower:
        return "Macleod's Clinical Examination"
    if "mandell" in lower:
        return "Mandell, Douglas, & Bennett's Infectious Diseases"
    if "nelson" in lower:
        return "Nelson Essentials of Pediatrics"
    if "robbins" in lower:
        return "Robbins & Cotran Pathologic Basis of Disease"
    if "goldman" in lower or "cecil" in lower:
        return "Goldman-Cecil Medicine (26th Ed.)"
    if "washington" in lower:
        return "The Washington Manual of Medical Therapeutics"
    return name.replace(".pdf", "").replace("_", " ").strip()


def sanitize_fts5_terms(query: str, max_terms: int = 8) -> list[str]:
    """Extract safe alphanumeric tokens >= 3 chars for SQLite FTS5 trigram MATCH."""
    tokens = re.findall(r"[A-Za-z0-9]{3,}", query.lower())
    seen: set[str] = set()
    cleaned: list[str] = []
    for tok in tokens:
        if tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        cleaned.append(tok)
        if len(cleaned) >= max_terms:
            break
    return cleaned


class HybridMedicalRetriever:
    """
    Hybrid Retriever over the 109,030-chunk medical textbook ChromaDB:
      - Dense semantic search (ChromaDB + mxbai-embed-large via Ollama)
      - Sparse lexical BM25 search (read-only SQLite FTS5 trigram index in chroma.sqlite3)
      - Reciprocal Rank Fusion (RRF) with page/source deduplication
    Gracefully degrades to BM25-only if Ollama embeddings are unavailable.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        enable_dense: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.enable_dense = enable_dense
        self._vector_store: Chroma | None = None
        self._dense_init_failed = False
        self._dense_retry_after = 0.0

    @property
    def sqlite_path(self) -> Path:
        return self.settings.chroma_sqlite_path

    def _connect_readonly(self) -> sqlite3.Connection:
        db_path = self.sqlite_path.resolve()
        if not db_path.exists():
            raise FileNotFoundError(
                f"Textbook database not found at {db_path}. "
                "Restore medical_langchain_db/chroma.sqlite3 or run baymax ingest."
            )
        return sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)

    def get_collection_stats(self) -> dict:
        """Inspect textbook collection stats safely in read-only mode."""
        if not self.sqlite_path.exists():
            return {"exists": False, "chunk_count": 0, "sources": []}
        try:
            conn = self._connect_readonly()
            try:
                count = conn.execute("SELECT count(*) FROM embeddings").fetchone()[0]
                raw_sources = [
                    r[0]
                    for r in conn.execute(
                        "SELECT DISTINCT string_value FROM embedding_metadata WHERE key='source'"
                    ).fetchall()
                ]
                return {
                    "exists": True,
                    "chunk_count": int(count),
                    "sources": sorted({normalize_book_title(s) for s in raw_sources}),
                }
            finally:
                conn.close()
        except Exception as exc:
            logger.warning("Failed to inspect Chroma SQLite stats: %s", exc)
            return {"exists": False, "chunk_count": 0, "sources": [], "error": str(exc)}

    def _get_vector_store(self) -> Chroma | None:
        if not self.enable_dense or self._dense_init_failed:
            return None
        if self._vector_store is not None:
            return self._vector_store
        if not self.sqlite_path.exists():
            self._dense_init_failed = True
            return None
        try:
            embeddings = OllamaEmbeddings(
                model=self.settings.embed_model,
                base_url=self.settings.ollama_base_url,
            )
            self._vector_store = Chroma(
                collection_name=self.settings.chroma_collection_name,
                persist_directory=str(self.settings.chroma_db_dir),
                embedding_function=embeddings,
            )
            return self._vector_store
        except Exception as exc:
            logger.warning("Dense ChromaDB init failed (falling back to BM25): %s", exc)
            self._dense_init_failed = True
            return None

    def search_bm25(self, query: str, k: int = 12) -> list[TextbookCitation]:
        """Execute lexical BM25 search via SQLite FTS5 trigram index."""
        if not self.sqlite_path.exists():
            return []

        terms = sanitize_fts5_terms(query)
        if not terms:
            return []

        # Build safe quoted FTS5 OR expression; BM25 naturally rewards documents matching more terms
        match_expr = " OR ".join(f'"{t}"' for t in terms)

        conn = self._connect_readonly()
        try:
            sql = """
                WITH fts_hits AS (
                    SELECT
                        rowid AS doc_id,
                        string_value AS doc_text,
                        bm25(embedding_fulltext_search) AS bm25_score
                    FROM embedding_fulltext_search
                    WHERE embedding_fulltext_search MATCH ?
                    ORDER BY bm25(embedding_fulltext_search) ASC
                    LIMIT ?
                )
                SELECT
                    f.doc_id,
                    f.doc_text,
                    f.bm25_score,
                    MAX(CASE WHEN m.key = 'source' THEN m.string_value END) AS source,
                    MAX(CASE WHEN m.key = 'page' THEN COALESCE(m.int_value, CAST(m.string_value AS INTEGER)) END) AS page
                FROM fts_hits f
                JOIN embedding_metadata m ON m.id = f.doc_id
                GROUP BY f.doc_id
                ORDER BY f.bm25_score ASC
            """
            rows = conn.execute(sql, (match_expr, k * 3)).fetchall()
        except sqlite3.OperationalError as exc:
            logger.warning("FTS5 BM25 query failed for %r: %s", query, exc)
            return []
        finally:
            conn.close()

        citations: list[TextbookCitation] = []
        seen_keys: set[tuple[str, str]] = set()
        for _rowid, doc_text, bm25_score, raw_source, page in rows:
            raw_src = raw_source or "Unknown"
            page_val = page if page is not None else "?"
            dedup_key = (raw_src, str(page_val))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            # SQLite FTS5 bm25() is negative (more negative = better match)
            normalized_score = round(max(0.0, -float(bm25_score)), 4)
            citations.append(
                TextbookCitation(
                    book_title=normalize_book_title(raw_src),
                    raw_source=raw_src,
                    page=page_val,
                    snippet=(doc_text or "")[:900].strip(),
                    score=normalized_score,
                    retrieval_method="bm25",
                )
            )
            if len(citations) >= k:
                break
        return citations

    def search_dense(self, query: str, k: int = 12) -> list[TextbookCitation]:
        """Execute semantic vector search via ChromaDB + Ollama embeddings with circuit-breaker cooldown."""
        if time.monotonic() < self._dense_retry_after:
            return []
        store = self._get_vector_store()
        if store is None:
            return []
        try:
            docs_and_scores = store.similarity_search_with_relevance_scores(query, k=k)
        except Exception as exc:
            logger.warning("Dense vector retrieval unavailable (%s); using BM25 fallback.", exc)
            self._dense_retry_after = time.monotonic() + 30.0
            return []

        citations: list[TextbookCitation] = []
        for doc, score in docs_and_scores:
            raw_src = str(doc.metadata.get("source", "Unknown"))
            page_val = doc.metadata.get("page", "?")
            citations.append(
                TextbookCitation(
                    book_title=normalize_book_title(raw_src),
                    raw_source=raw_src,
                    page=page_val,
                    snippet=doc.page_content[:900].strip(),
                    score=round(float(score), 4),
                    retrieval_method="dense",
                )
            )
        return citations

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        dense_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rrf_k: int = 60,
        expand_query: bool = False,
    ) -> list[TextbookCitation]:
        """Retrieve top-k textbook passages using RRF over dense + BM25 rankings."""
        effective_query = (
            expand_clinical_query(query, use_llm=False).expanded_query if expand_query else query
        )
        top_k = k or self.settings.rag_top_k
        candidate_k = max(top_k * 2, 12)

        bm25_hits = self.search_bm25(effective_query, k=candidate_k)
        dense_hits = self.search_dense(effective_query, k=candidate_k) if self.enable_dense else []

        if not dense_hits and not bm25_hits:
            return []
        if not dense_hits:
            return bm25_hits[:top_k]
        if not bm25_hits:
            return dense_hits[:top_k]

        fused: dict[tuple[str, str], dict] = {}

        def _accumulate(hits: Iterable[TextbookCitation], weight: float, source_tag: str) -> None:
            for rank, hit in enumerate(hits, start=1):
                key = (hit.raw_source or hit.book_title, str(hit.page))
                rrf_contrib = weight / (rrf_k + rank)
                if key not in fused:
                    fused[key] = {
                        "citation": hit.model_copy(),
                        "score": rrf_contrib,
                        "methods": {source_tag},
                    }
                else:
                    fused[key]["score"] += rrf_contrib
                    fused[key]["methods"].add(source_tag)

        _accumulate(dense_hits, dense_weight, "dense")
        _accumulate(bm25_hits, bm25_weight, "bm25")

        ranked = sorted(fused.values(), key=lambda x: x["score"], reverse=True)[:top_k]
        results: list[TextbookCitation] = []
        for entry in ranked:
            cit: TextbookCitation = entry["citation"]
            methods = entry["methods"]
            method = "hybrid" if len(methods) > 1 else next(iter(methods))
            results.append(
                cit.model_copy(
                    update={
                        "score": round(entry["score"], 5),
                        "retrieval_method": method,
                    }
                )
            )
        return results

    @staticmethod
    def format_citations_for_prompt(citations: list[TextbookCitation]) -> str:
        """Format retrieved passages with clean academic citations for LLM grounding."""
        if not citations:
            return "No matching textbook passages retrieved."
        blocks: list[str] = []
        for i, cit in enumerate(citations, start=1):
            blocks.append(
                f"[{i}] {cit.book_title} (p. {cit.page}) [{cit.retrieval_method}]\n"
                f"{cit.snippet}"
            )
        return "\n\n---\n\n".join(blocks)

