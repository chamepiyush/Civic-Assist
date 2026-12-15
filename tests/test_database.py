"""Tests for SQLite complaint persistence, filtering, and dashboard stats."""

from pathlib import Path

from app.database import ComplaintDatabase


def test_sqlite_crud_filtering_and_stats(tmp_path: Path) -> None:
    db = ComplaintDatabase(tmp_path / "civic.db")

    rec1 = db.create_complaint(
        reporter_name="Asha",
        reporter_contact="asha@example.com",
        title="Garbage pile at bus stop",
        description="Uncollected trash bags piling up at the main bus stand.",
        location="MG Road Bus Stand",
        latitude=28.61,
        longitude=77.21,
        image_path="/tmp/trash.jpg",
        category="Garbage & Sanitation",
        priority="High",
        department="Solid Waste Management (SWM) Division",
        ai_summary="Garbage pile at MG Road Bus Stand",
        recommended_action="Dispatch compactor truck.",
        rag_guidance="SWM SOP",
        analysis_source="rule-fallback",
    )
    rec2 = db.create_complaint(
        reporter_name="Ravi",
        reporter_contact="",
        title="Broken streetlight",
        description="Pole #14 is completely dark near hospital gate.",
        location="City Hospital Gate",
        latitude=None,
        longitude=None,
        image_path=None,
        category="Streetlights & Electricity",
        priority="Critical",
        department="Municipal Electrical & Street Lighting Wing",
        ai_summary="Dark streetlight near hospital",
        recommended_action="Dispatch ladder van.",
        rag_guidance="Electrical SOP",
        analysis_source="ollama:llama3.2",
    )

    assert rec1.id.startswith("CIV-")
    assert db.get_complaint(rec1.id) is not None
    assert len(db.list_complaints()) == 2
    assert len(db.list_complaints(category="Garbage & Sanitation")) == 1
    assert len(db.list_complaints(priority="Critical")) == 1
    assert len(db.list_complaints(query="hospital")) == 1

    updated = db.update_complaint(
        rec1.id, status="Resolved", admin_notes="Cleared and sanitized."
    )
    assert updated is not None
    assert updated.status == "Resolved"
    assert updated.admin_notes == "Cleared and sanitized."

    stats = db.get_stats()
    assert stats.total == 2
    assert stats.by_status["Resolved"] == 1
    assert stats.by_status["Open"] == 1
    assert stats.by_category["Garbage & Sanitation"] == 1
    assert stats.by_priority["Critical"] == 1
