"""End-to-end FastAPI endpoint tests covering image upload, dashboard, RAG, and agent."""

from fastapi.testclient import TestClient

from tests.conftest import make_test_image_bytes


def test_frontend_assets_served(api_client: TestClient) -> None:
    index_resp = api_client.get("/")
    assert index_resp.status_code == 200
    assert "CivicAssist" in index_resp.text

    css_resp = api_client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "--green-700" in css_resp.text

    js_resp = api_client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "refreshHealthAndSummary" in js_resp.text


def test_full_complaint_lifecycle_and_admin_endpoints(api_client: TestClient) -> None:
    # 1. Health endpoint
    health = api_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # 2. Citizen submits complaint with image upload
    img_bytes = make_test_image_bytes()
    resp1 = api_client.post(
        "/complaints",
        data={
            "reporter_name": "Meera",
            "title": "Garbage dumped on footpath",
            "description": "Large pile of uncollected garbage blocking the pedestrian footpath.",
            "location": "Link Road, Ward 5",
        },
        files={"image": ("garbage.png", img_bytes, "image/png")},
    )
    assert resp1.status_code == 201
    body1 = resp1.json()
    cid1 = body1["complaint"]["id"]
    assert body1["complaint"]["category"] == "Garbage & Sanitation"
    assert body1["complaint"]["image_url"] is not None
    assert len(body1["guideline_matches"]) >= 1

    # Verify uploaded image is served via /uploads
    img_fetch = api_client.get(body1["complaint"]["image_url"])
    assert img_fetch.status_code == 200
    assert img_fetch.content == img_bytes

    # 3. Second similar complaint finds the first via FAISS
    resp2 = api_client.post(
        "/complaints",
        data={
            "title": "Trash heap near Link Road",
            "description": "Overflowing garbage bags on footpath at Link Road.",
            "location": "Link Road, Ward 5",
        },
    )
    assert resp2.status_code == 201
    body2 = resp2.json()
    similar_ids = [s["complaint_id"] for s in body2["similar_complaints"]]
    assert cid1 in similar_ids

    # 4. Admin lists & filters complaints
    listed = api_client.get("/complaints", params={"category": "Garbage & Sanitation"})
    assert listed.status_code == 200
    assert len(listed.json()) == 2

    # 5. Admin updates status
    patch = api_client.patch(
        f"/complaints/{cid1}/status",
        json={"status": "Resolved", "admin_notes": "Compactor cleared site."},
    )
    assert patch.status_code == 200
    assert patch.json()["status"] == "Resolved"
    assert patch.json()["admin_notes"] == "Compactor cleared site."

    # 6. Dashboard stats reflect changes
    stats = api_client.get("/stats")
    assert stats.status_code == 200
    assert stats.json()["total"] == 2
    assert stats.json()["by_status"]["Resolved"] == 1
    assert stats.json()["by_status"]["Open"] == 1

    # 7. RAG endpoint answers SOP query
    rag_resp = api_client.post(
        "/rag/query",
        json={"query": "What is the SLA for overflowing garbage bin?", "top_k": 2},
    )
    assert rag_resp.status_code == 200
    assert "Garbage" in rag_resp.json()["answer"]

    # 8. Agent chat endpoint invokes tools
    agent_resp = api_client.post(
        "/agent/chat",
        json={"message": f"Mark {body2['complaint']['id']} as In Progress"},
    )
    assert agent_resp.status_code == 200
    assert agent_resp.json()["tool_calls"][0]["tool_name"] == "update_complaint_status"
    updated_c2 = api_client.get(f"/complaints/{body2['complaint']['id']}").json()
    assert updated_c2["status"] == "In Progress"
