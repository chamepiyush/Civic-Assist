"""FAISS vector store for indexing and retrieving similar civic complaints."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock

import faiss
import numpy as np

from app.config import FAISS_DIR
from app.embeddings import Embedder
from app.schemas import ComplaintRecord


class ComplaintVectorStore:
    """Persisted FAISS IndexFlatIP store mapping vector positions to complaint IDs."""

    def __init__(
        self,
        embedder: Embedder,
        index_dir: Path | str | None = None,
    ) -> None:
        self.embedder = embedder
        self.index_dir = Path(index_dir) if index_dir is not None else FAISS_DIR
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "complaints.index"
        self.map_path = self.index_dir / "complaints_ids.json"
        self._lock = Lock()
        self.complaint_ids: list[str] = []
        self.index = self._load_or_create()

    def _load_or_create(self) -> faiss.IndexFlatIP:
        if self.index_path.exists() and self.map_path.exists():
            index = faiss.read_index(str(self.index_path))
            ids = json.loads(self.map_path.read_text(encoding="utf-8"))
            if index.ntotal == len(ids):
                self.complaint_ids = ids
                return index
        return faiss.IndexFlatIP(self.embedder.dimension)

    def _save(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        self.map_path.write_text(
            json.dumps(self.complaint_ids, indent=2), encoding="utf-8"
        )

    @staticmethod
    def build_document_text(
        *,
        title: str,
        description: str,
        location: str,
        category: str = "",
    ) -> str:
        """Create canonical text representation for complaint embedding."""
        parts = [title.strip(), description.strip(), f"Location: {location.strip()}"]
        if category:
            parts.append(f"Category: {category.strip()}")
        return " | ".join(part for part in parts if part)

    def add_complaint(self, record: ComplaintRecord) -> None:
        """Embed and add a complaint record to the FAISS index."""
        text = self.build_document_text(
            title=record.title,
            description=record.description,
            location=record.location,
            category=record.category,
        )
        vector = self.embedder.encode([text])
        if vector.shape[1] != self.index.d:
            self.index = faiss.IndexFlatIP(vector.shape[1])
            self.complaint_ids = []

        with self._lock:
            if record.id in self.complaint_ids:
                return
            self.index.add(np.ascontiguousarray(vector, dtype=np.float32))
            self.complaint_ids.append(record.id)
            self._save()

    def search_similar(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        exclude_id: str | None = None,
        min_score: float = 0.15,
    ) -> list[tuple[str, float]]:
        """Return (complaint_id, similarity_score) pairs ranked by cosine similarity."""
        with self._lock:
            if self.index.ntotal == 0:
                return []

            vector = self.embedder.encode([query_text])
            fetch_k = min(self.index.ntotal, top_k + (1 if exclude_id else 0))
            scores, indices = self.index.search(
                np.ascontiguousarray(vector, dtype=np.float32), fetch_k
            )

            results: list[tuple[str, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.complaint_ids):
                    continue
                cid = self.complaint_ids[idx]
                if exclude_id and cid == exclude_id:
                    continue
                clipped = float(max(0.0, min(1.0, score)))
                if clipped < min_score:
                    continue
                results.append((cid, round(clipped, 4)))
                if len(results) >= top_k:
                    break
            return results

    def rebuild(self, records: list[ComplaintRecord]) -> None:
        """Rebuild the FAISS index from scratch from SQLite records."""
        with self._lock:
            self.complaint_ids = []
            if not records:
                self.index = faiss.IndexFlatIP(self.embedder.dimension)
                self._save()
                return

            texts = [
                self.build_document_text(
                    title=r.title,
                    description=r.description,
                    location=r.location,
                    category=r.category,
                )
                for r in records
            ]
            vectors = self.embedder.encode(texts)
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
            self.complaint_ids = [r.id for r in records]
            self._save()
