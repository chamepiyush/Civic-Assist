"""Tests for FAISS vector similarity search and RAG resolution guideline retrieval."""

from pathlib import Path

from app.database import ComplaintDatabase
from app.embeddings import HashingFallbackEmbedder
from app.rag import ResolutionRAG
from app.vector_store import ComplaintVectorStore


def test_faiss_similarity_and_persistence(tmp_path: Path) -> None:
    embedder = HashingFallbackEmbedder(dimension=384)
    db = ComplaintDatabase(tmp_path / "vec.db")
    store = ComplaintVectorStore(embedder=embedder, index_dir=tmp_path / "faiss")

    c1 = db.create_complaint(
        reporter_name="Citizen 1",
        reporter_contact="",
        title="Huge pothole on Elm Street",
        description="Deep pothole filled with rainwater on Elm Street near school.",
        location="Elm Street",
        latitude=None,
        longitude=None,
        image_path=None,
        category="Roads & Potholes",
        priority="High",
        department="Public Works",
        ai_summary="Deep pothole on Elm Street",
        recommended_action="Patch road",
        rag_guidance="",
        analysis_source="rule-fallback",
    )
    c2 = db.create_complaint(
        reporter_name="Citizen 2",
        reporter_contact="",
        title="Overflowing garbage bin",
        description="Trash bin overflowing with plastic waste near market.",
        location="Central Market",
        latitude=None,
        longitude=None,
        image_path=None,
        category="Garbage & Sanitation",
        priority="Medium",
        department="SWM",
        ai_summary="Overflowing garbage bin",
        recommended_action="Clear waste",
        rag_guidance="",
        analysis_source="rule-fallback",
    )
    store.add_complaint(c1)
    store.add_complaint(c2)

    # Reload from disk to verify FAISS persistence
    reloaded = ComplaintVectorStore(embedder=embedder, index_dir=tmp_path / "faiss")
    assert reloaded.index.ntotal == 2

    matches = reloaded.search_similar(
        "Deep pothole on Elm Street causing traffic trouble", top_k=2, min_score=0.05
    )
    assert matches
    assert matches[0][0] == c1.id


def test_rag_retrieves_relevant_guideline() -> None:
    kb_dir = Path(__file__).resolve().parent.parent / "knowledge_base"
    rag = ResolutionRAG(
        embedder=HashingFallbackEmbedder(dimension=384),
        knowledge_dir=kb_dir,
    )
    assert len(rag.chunks) >= 7

    matches = rag.retrieve("Broken water pipeline and sewage overflow on main street", top_k=2)
    assert matches
    assert "Water" in matches[0].section or "Drainage" in matches[0].section
