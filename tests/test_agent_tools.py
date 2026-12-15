"""Tests for CivicAgentToolbox backend functions and Ollama tool-calling integration."""

from unittest.mock import MagicMock

from app.llm_agent import OllamaCivicEngine
from tests.conftest import AppContainer


def test_agent_toolbox_end_to_end(test_container: AppContainer) -> None:
    toolbox = test_container.toolbox

    reg = toolbox.register_complaint(
        description="Sparking live electric wire hanging from streetlight pole",
        location="Station Road Corner",
        title="Exposed sparking wire",
    )
    assert reg["id"].startswith("CIV-")
    assert reg["category"] == "Streetlights & Electricity"
    assert reg["priority"] == "Critical"

    found = toolbox.search_complaints(query="Station Road")
    assert len(found) == 1
    assert found[0]["id"] == reg["id"]

    guidelines = toolbox.get_resolution_guidelines("sparking wire streetlight")
    assert len(guidelines) >= 1
    assert "Streetlights" in guidelines[0]["section"]

    updated = toolbox.update_complaint_status(
        complaint_id=reg["id"],
        status="In Progress",
        admin_notes="Feeder isolated and crew dispatched.",
    )
    assert updated["status"] == "In Progress"

    # Second similar issue should match the first in FAISS
    reg2 = toolbox.register_complaint(
        description="Another sparking wire near Station Road streetlight",
        location="Station Road",
    )
    similar = toolbox.find_similar_complaints(
        "sparking wire streetlight Station Road", top_k=3
    )
    ids = {item["complaint_id"] for item in similar}
    assert reg["id"] in ids
    assert reg2["id"] in ids


def test_ollama_tool_calling_loop_with_mocked_client(
    test_container: AppContainer,
) -> None:
    engine = OllamaCivicEngine()
    engine.list_available_models = lambda: ["llama3.2:latest"]  # type: ignore[method-assign]

    mock_client = MagicMock()
    # Round 1: model requests register_complaint tool
    mock_client.chat.side_effect = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "register_complaint",
                            "arguments": {
                                "description": "Overflowing garbage dump near school gate",
                                "location": "Oak Avenue School Gate",
                            },
                        }
                    }
                ],
            }
        },
        # Round 2: model returns final confirmation message
        {
            "message": {
                "role": "assistant",
                "content": "I have registered the garbage complaint at Oak Avenue School Gate.",
            }
        },
    ]
    engine._get_client = lambda: mock_client  # type: ignore[method-assign]

    resp = engine.run_agent_turn(
        "Please register a garbage dump complaint at Oak Avenue School Gate",
        test_container.toolbox,
    )
    assert resp.used_llm is True
    assert resp.model_used == "llama3.2:latest"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].tool_name == "register_complaint"
    assert test_container.db.get_stats().total == 1
