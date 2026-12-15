"""Tests for LangChain PDF decisioning, visible workflow stages, and user validation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.embeddings import HashingFallbackEmbedder
from app.langchain_pdf import LangChainPDFAdvisor


def test_langchain_pdf_advisor_reads_f18_and_decides(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parent.parent
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "F18.pdf").write_bytes((project_root / "F18.pdf").read_bytes())

    advisor = LangChainPDFAdvisor(
        embedder=HashingFallbackEmbedder(dimension=384),
        pdf_dir=pdf_dir,
        knowledge_dir=project_root / "knowledge_base",
        index_dir=tmp_path / "pdf_faiss",
    )

    stats = advisor.get_index_stats()
    assert stats["pdf_count"] == 1
    assert "F18.pdf" in stats["pdf_files"]
    assert stats["pdf_chunks"] >= 3

    decision = advisor.decide_issue_action(
        category="Water & Drainage",
        priority="Critical",
        title="Main water pipeline burst near junction",
        description="Water pressure dropped and sewage mixing suspected near drinking water line.",
        location="Ward 4 Main Road",
    )
    assert decision.escalation_level.startswith("Level 2")
    assert "4 hours" in decision.sla_window
    assert len(decision.action_steps) >= 3
    assert len(decision.citations) >= 1
    assert decision.citations[0].source == "F18.pdf"


def test_workflow_and_user_validation_reopen_escalation_and_closure(
    api_client: TestClient,
) -> None:
    # 1. Submit complaint -> auto-categorized + LangChain PDF decision + 5 workflow steps
    submit_resp = api_client.post(
        "/complaints",
        data={
            "reporter_name": "Kiran",
            "title": "Blocked storm water drain",
            "description": "Storm water drain overflowing after rain on Station Road.",
            "location": "Station Road, Ward 7",
        },
    )
    assert submit_resp.status_code == 201
    complaint = submit_resp.json()["complaint"]
    cid = complaint["id"]
    assert complaint["category"] == "Water & Drainage"
    assert complaint["langchain_decision"] is not None
    assert len(complaint["workflow_steps"]) == 5
    assert complaint["workflow_steps"][0]["state"] == "completed"
    assert complaint["workflow_steps"][1]["state"] == "completed"
    assert complaint["user_validation_status"] == "Not Requested"

    # 2. Admin changes priority to Critical and re-runs LangChain PDF decision
    dec_resp = api_client.patch(
        f"/complaints/{cid}/status",
        json={
            "status": "In Progress",
            "priority": "Critical",
            "admin_notes": "Jetting truck dispatched to Station Road.",
            "re_evaluate_decision": True,
        },
    )
    assert dec_resp.status_code == 200
    in_prog = dec_resp.json()
    assert in_prog["status"] == "In Progress"
    assert in_prog["escalation_level"].startswith("Level 2")
    step_map = {s["key"]: s for s in in_prog["workflow_steps"]}
    assert step_map["execution"]["state"] == "in_progress"

    # Explicit decision endpoint also succeeds
    explicit_dec = api_client.post(f"/complaints/{cid}/decision")
    assert explicit_dec.status_code == 200
    assert explicit_dec.json()["decision"]["citations"]

    # 3. Admin marks work done and requests user validation
    pending_resp = api_client.patch(
        f"/complaints/{cid}/status",
        json={
            "status": "Pending Validation",
            "admin_notes": "Drain cleared and flow verified.",
        },
    )
    assert pending_resp.status_code == 200
    pending_c = pending_resp.json()
    assert pending_c["status"] == "Pending Validation"
    assert pending_c["user_validation_status"] == "Pending"
    step_map = {s["key"]: s for s in pending_c["workflow_steps"]}
    assert step_map["execution"]["state"] == "completed"
    assert step_map["user_validation"]["state"] == "in_progress"

    # 4. Citizen reports NOT solved -> reopens to In Progress & escalates to Level 3
    reject_val = api_client.post(
        f"/complaints/{cid}/validate",
        json={
            "solved": False,
            "feedback": "Water is still backing up near the corner.",
            "citizen_name": "Kiran",
        },
    )
    assert reject_val.status_code == 200
    reopened = reject_val.json()
    assert reopened["status"] == "In Progress"
    assert reopened["user_validation_status"] == "Not Solved"
    assert reopened["escalation_level"].startswith("Level 3")
    step_map = {s["key"]: s for s in reopened["workflow_steps"]}
    assert step_map["user_validation"]["state"] == "reopened"
    assert step_map["execution"]["state"] == "in_progress"

    # 5. Admin fixes again -> Pending Validation -> Citizen confirms Solved -> Resolved
    api_client.patch(
        f"/complaints/{cid}/status",
        json={"status": "Pending Validation", "admin_notes": "Replaced broken grate and flushed culvert."},
    )
    confirm_val = api_client.post(
        f"/complaints/{cid}/validate",
        json={
            "solved": True,
            "feedback": "Drainage is completely clear now.",
            "citizen_name": "Kiran",
        },
    )
    assert confirm_val.status_code == 200
    closed = confirm_val.json()
    assert closed["status"] == "Resolved"
    assert closed["user_validation_status"] == "Verified Solved"
    step_map = {s["key"]: s for s in closed["workflow_steps"]}
    assert step_map["user_validation"]["state"] == "completed"
    assert step_map["closure"]["state"] == "completed"
