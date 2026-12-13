"""Tests for HybridMedicalRetriever over the recovered 109,030-chunk ChromaDB."""

from baymax.rag.hybrid_retriever import (
    HybridMedicalRetriever,
    normalize_book_title,
    sanitize_fts5_terms,
)
from baymax.schemas import TextbookCitation


def test_normalize_book_titles():
    assert "Harrison's" in normalize_book_title("Harrisons-Principles-of-Internal-Medicine-21st-Edition.pdf")
    assert "Goldman-Cecil" in normalize_book_title(
        "goldman-cecil-medicine-26nbsped-9780323532662-9780323760188_compress.pdf"
    )
    assert "Kumar & Clark" in normalize_book_title("Kumar and Clarks's Clinical Medicine. 10th Edition.pdf")


def test_sanitize_fts5_terms_filters_punctuation_and_stopwords():
    terms = sanitize_fts5_terms("Patient experiencing high-fever, dengue! 123?")
    assert "fever" in terms
    assert "dengue" in terms
    assert "experiencing" not in terms
    assert "patient" not in terms


def test_recovered_chroma_stats_and_bm25_search():
    retriever = HybridMedicalRetriever(enable_dense=False)
    stats = retriever.get_collection_stats()
    assert stats["exists"] is True
    assert stats["chunk_count"] >= 109030
    assert len(stats["sources"]) >= 8

    results = retriever.retrieve("dengue fever hemorrhagic rash", k=5)
    assert len(results) == 5
    assert all(isinstance(r, TextbookCitation) for r in results)
    assert all(r.retrieval_method == "bm25" for r in results)
    assert any("dengue" in r.snippet.lower() for r in results)


def test_rrf_fusion_combines_dense_and_bm25(monkeypatch):
    retriever = HybridMedicalRetriever(enable_dense=True)

    dense_mock = [
        TextbookCitation(book_title="Harrison's", raw_source="h.pdf", page=10, snippet="dense A", score=0.9, retrieval_method="dense"),
        TextbookCitation(book_title="Robbins", raw_source="r.pdf", page=20, snippet="dense B", score=0.8, retrieval_method="dense"),
    ]
    bm25_mock = [
        TextbookCitation(book_title="Robbins", raw_source="r.pdf", page=20, snippet="dense B", score=12.0, retrieval_method="bm25"),
        TextbookCitation(book_title="Kumar", raw_source="k.pdf", page=30, snippet="bm25 C", score=10.0, retrieval_method="bm25"),
    ]

    monkeypatch.setattr(retriever, "search_dense", lambda q, k=12: dense_mock)
    monkeypatch.setattr(retriever, "search_bm25", lambda q, k=12: bm25_mock)

    fused = retriever.retrieve("test query", k=3)
    assert len(fused) == 3
    # Item appearing in both rankings ("r.pdf", 20) should rank #1 with method="hybrid"
    assert fused[0].raw_source == "r.pdf"
    assert fused[0].retrieval_method == "hybrid"

