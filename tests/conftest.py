"""Shared pytest fixtures for CivicAssist unit and API tests."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.embeddings import HashingFallbackEmbedder
from app.llm_agent import OllamaCivicEngine
from app.main import AppContainer, build_container, create_app


class OfflineOllamaEngine(OllamaCivicEngine):
    """Test double simulating Ollama with no pulled models unless overridden."""

    def list_available_models(self) -> list[str]:
        return []


@pytest.fixture()
def test_container(tmp_path: Path) -> AppContainer:
    kb_source = PROJECT_ROOT / "knowledge_base"
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    f18 = PROJECT_ROOT / "F18.pdf"
    if f18.exists():
        (pdf_dir / "F18.pdf").write_bytes(f18.read_bytes())

    return build_container(
        db_path=tmp_path / "test_civic.db",
        upload_dir=tmp_path / "uploads",
        faiss_dir=tmp_path / "faiss",
        pdf_faiss_dir=tmp_path / "pdf_faiss",
        knowledge_dir=kb_source,
        pdf_dir=pdf_dir,
        embedder=HashingFallbackEmbedder(dimension=384),
        llm_engine=OfflineOllamaEngine(),
    )


@pytest.fixture()
def api_client(test_container: AppContainer) -> TestClient:
    app = create_app(container=test_container)
    return TestClient(app)


def make_test_image_bytes(color: tuple[int, int, int] = (200, 50, 50)) -> bytes:
    img = Image.new("RGB", (64, 64), color=color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
