"""RAG knowledge base indexer and retriever over municipal resolution guidelines."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from app.config import KNOWLEDGE_BASE_DIR
from app.embeddings import Embedder
from app.schemas import GuidelineMatch


@dataclass(frozen=True)
class KnowledgeChunk:
    """A single indexed section from the municipal guidelines."""

    source: str
    section: str
    content: str


class ResolutionRAG:
    """Indexes markdown resolution SOPs with Sentence Transformers + FAISS."""

    def __init__(
        self,
        embedder: Embedder,
        knowledge_dir: Path | str | None = None,
    ) -> None:
        self.embedder = embedder
        self.knowledge_dir = (
            Path(knowledge_dir) if knowledge_dir is not None else KNOWLEDGE_BASE_DIR
        )
        self.chunks: list[KnowledgeChunk] = []
        self.index: faiss.IndexFlatIP | None = None
        self.reload()

    def _chunk_markdown(self, file_path: Path) -> list[KnowledgeChunk]:
        raw = file_path.read_text(encoding="utf-8")
        sections = re.split(r"(?m)^##\s+", raw)
        chunks: list[KnowledgeChunk] = []

        for block in sections:
            cleaned = block.strip()
            if not cleaned or cleaned.startswith("# "):
                continue
            lines = cleaned.splitlines()
            heading = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
            full_text = f"{heading}\n{body}".strip()
            chunks.append(
                KnowledgeChunk(
                    source=file_path.name,
                    section=heading,
                    content=full_text,
                )
            )
        return chunks

    def reload(self) -> None:
        """Load and embed all markdown files in the knowledge base directory."""
        self.chunks = []
        if self.knowledge_dir.exists():
            for md_file in sorted(self.knowledge_dir.glob("*.md")):
                self.chunks.extend(self._chunk_markdown(md_file))

        if not self.chunks:
            self.index = faiss.IndexFlatIP(self.embedder.dimension)
            return

        vectors = self.embedder.encode([c.content for c in self.chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def retrieve(self, query: str, top_k: int = 3) -> list[GuidelineMatch]:
        """Return the top-k matching resolution SOP chunks for a query."""
        if not self.chunks or self.index is None or self.index.ntotal == 0:
            return []

        vector = self.embedder.encode([query])
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(
            np.ascontiguousarray(vector, dtype=np.float32), k
        )

        matches: list[GuidelineMatch] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            matches.append(
                GuidelineMatch(
                    source=chunk.source,
                    section=chunk.section,
                    content=chunk.content,
                    score=round(float(max(0.0, min(1.0, score))), 4),
                )
            )
        return matches

    @staticmethod
    def format_guidance_summary(matches: list[GuidelineMatch]) -> str:
        """Build a concise deterministic guidance block from retrieved SOP and PDF chunks."""
        if not matches:
            return "No specific municipal resolution guideline found. Escalate to General Municipal Grievance Cell."

        blocks: list[str] = []
        for idx, match in enumerate(matches[:2]):
            lines = [f"Matched Guideline: {match.section} ({match.source})"]
            body_lines = match.content.splitlines()
            start_idx = 1 if idx == 0 and len(body_lines) > 1 else 0
            for line in body_lines[start_idx:]:
                stripped = line.strip()
                if stripped:
                    lines.append(stripped)
            blocks.append("\n".join(lines[:8]))
        return "\n\n".join(blocks)
