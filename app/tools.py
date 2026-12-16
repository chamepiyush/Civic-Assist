"""Agent tools executing backend functions for search, RAG, registration, and updates."""

from __future__ import annotations

import json
import math
import re
from difflib import SequenceMatcher
from typing import Any, Callable

from app.config import (
    CATEGORIES, CATEGORY_DEPARTMENT_MAP, ISSUE_DOMAIN_CATEGORY,
    ISSUE_DOMAIN_DEPARTMENT, PRIORITIES, STATUSES,
)
from app.database import ComplaintDatabase
from app.langchain_pdf import LangChainPDFAdvisor
from app.rag import ResolutionRAG
from app.schemas import (
    ComplaintAnalysis,
    ComplaintCreate,
    ComplaintRecord,
    ComplaintSubmissionResponse,
    GuidelineMatch,
    PDFDecisionOutput,
    SimilarComplaint,
)
from app.vector_store import ComplaintVectorStore
from app.vision import CivicImageAssessor


class CivicService:
    """Core orchestration service connecting SQLite, FAISS, RAG, LangChain PDFs, and AI triage."""

    def __init__(
        self,
        db: ComplaintDatabase,
        vector_store: ComplaintVectorStore,
        rag: ResolutionRAG,
        analyzer: Callable[..., tuple[ComplaintAnalysis, str]],
        pdf_advisor: LangChainPDFAdvisor | None = None,
        model_selector: Callable[[], str | None] | None = None,
        image_assessor: CivicImageAssessor | None = None,
    ) -> None:
        self.db = db
        self.vector_store = vector_store
        self.rag = rag
        self.analyzer = analyzer
        self.pdf_advisor = pdf_advisor
        self.model_selector = model_selector
        self.image_assessor = image_assessor or CivicImageAssessor()

    @staticmethod
    def _normalize_location(value: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", (value or "").casefold()))

    @classmethod
    def _same_place(cls, left: ComplaintCreate, right: ComplaintRecord) -> bool:
        if all(value is not None for value in (left.latitude, left.longitude, right.latitude, right.longitude)):
            lat1, lon1, lat2, lon2 = map(
                math.radians,
                (left.latitude, left.longitude, right.latitude, right.longitude),
            )
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            haversine = (
                math.sin(dlat / 2) ** 2
                + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
            )
            haversine = min(1.0, max(0.0, haversine))
            distance_m = 6_371_000 * 2 * math.atan2(math.sqrt(haversine), math.sqrt(1 - haversine))
            return distance_m <= 100

        new_location = cls._normalize_location(left.location)
        old_location = cls._normalize_location(right.location)
        if not new_location or not old_location:
            return False
        if new_location == old_location:
            return True
        if min(len(new_location), len(old_location)) < 14:
            return False
        return SequenceMatcher(None, new_location, old_location).ratio() >= 0.92

    def _find_duplicate_issue(
        self,
        *,
        payload: ComplaintCreate,
        domain: str,
        category: str,
    ) -> tuple[ComplaintRecord, dict[str, float | str]] | None:
        candidates = self.db.duplicate_candidates(domain)
        location_matches = [
            candidate for candidate in candidates if self._same_place(payload, candidate)
        ]
        if not location_matches:
            return None

        incoming_text = f"Category: {category} | {payload.title} | {payload.description}"
        candidate_texts = [
            f"Category: {candidate.category} | {candidate.title} | {candidate.description}"
            for candidate in location_matches
        ]
        vectors = self.vector_store.embedder.encode([incoming_text, *candidate_texts])
        incoming_vector = vectors[0]
        image_vector = self.image_assessor.duplicate_embedding(payload.image_path)
        matches: list[tuple[float, ComplaintRecord, dict[str, float | str]]] = []

        for index, candidate in enumerate(location_matches, start=1):
            text_score = float((incoming_vector * vectors[index]).sum())
            image_score: float | None = None
            if image_vector is not None and candidate.image_path:
                candidate_vector = self.image_assessor.duplicate_embedding(candidate.image_path)
                if candidate_vector is not None and len(candidate_vector) == len(image_vector):
                    image_score = float(sum(a * b for a, b in zip(image_vector, candidate_vector)))

            text_match = text_score >= 0.86
            cnn_match = text_score >= 0.70 and image_score is not None and image_score >= 0.93
            if text_match or cnn_match:
                signals: dict[str, float | str] = {
                    "method": "location+text+cnn" if cnn_match and not text_match else "location+text",
                    "text_similarity": round(text_score, 4),
                }
                if image_score is not None:
                    signals["cnn_image_similarity"] = round(image_score, 4)
                combined_score = max(text_score, image_score or 0.0)
                matches.append((combined_score, candidate, signals))

        if not matches:
            return None
        _, best_candidate, signals = max(matches, key=lambda match: match[0])
        return best_candidate, signals

    def find_similar(
        self,
        *,
        query_text: str,
        top_k: int = 5,
        exclude_id: str | None = None,
    ) -> list[SimilarComplaint]:
        """Find similar past complaints using FAISS and hydrate details from SQLite."""
        matches = self.vector_store.search_similar(
            query_text, top_k=top_k, exclude_id=exclude_id
        )
        results: list[SimilarComplaint] = []
        for complaint_id, score in matches:
            rec = self.db.get_complaint(complaint_id)
            if rec is None:
                continue
            results.append(
                SimilarComplaint(
                    complaint_id=rec.id,
                    title=rec.title,
                    description=rec.description,
                    location=rec.location,
                    category=rec.category,
                    priority=rec.priority,
                    status=rec.status,
                    similarity_score=score,
                )
            )
        return results

    def submit_complaint(
        self, payload: ComplaintCreate, *, reporter_user_id: str | None = None
    ) -> ComplaintSubmissionResponse:
        """Classify to a supported service, retrieve its PDFs, decide, then persist."""
        query_text = self.vector_store.build_document_text(
            title=payload.title or payload.description[:80],
            description=payload.description,
            location=payload.location,
        )
        # First-pass NLP classification is intentionally performed before choosing a manual.
        analysis, analysis_source = self.analyzer(
            title=payload.title,
            description=payload.description,
            location=payload.location,
            image_path=payload.image_path,
            rag_context="",
        )
        legacy_domain = {
            "Roads & Potholes": "roads_traffic_pedestrian",
            "Traffic & Encroachment": "roads_traffic_pedestrian",
            "Water & Drainage": "water_drainage",
            "Garbage & Sanitation": "solid_waste_sanitation",
        }
        domain = analysis.issue_domain
        if domain == "out_of_scope" and analysis.category in legacy_domain:
            domain = legacy_domain[analysis.category]  # type: ignore[assignment]

        if domain == "out_of_scope":
            return ComplaintSubmissionResponse(
                complaint=None,
                in_scope=False,
                assistant_reply=analysis.assistant_reply or analysis.recommended_action,
            )

        if analysis.issue_domain != domain:
            analysis.issue_domain = domain  # type: ignore[assignment]

        image_assessment = self.image_assessor.assess(payload.image_path)
        duplicate = self._find_duplicate_issue(
            payload=payload,
            domain=domain,
            category=analysis.category,
        )
        if duplicate is not None:
            existing, signals = duplicate
            grouped_issue = self.db.add_duplicate_report(
                existing.id,
                reporter_name=payload.reporter_name,
                reporter_contact=payload.reporter_contact,
                reporter_user_id=reporter_user_id,
                title=payload.title or analysis.summary,
                description=payload.description,
                location=payload.location,
                latitude=payload.latitude,
                longitude=payload.longitude,
                image_path=payload.image_path,
                image_assessment=image_assessment,
                match_signals=signals,
            )
            if grouped_issue is not None:
                similarity = float(signals.get("text_similarity", 0.0))
                return ComplaintSubmissionResponse(
                    complaint=grouped_issue,
                    similar_complaints=[
                        SimilarComplaint(
                            complaint_id=grouped_issue.id,
                            title=grouped_issue.title,
                            description=grouped_issue.description,
                            location=grouped_issue.location,
                            category=grouped_issue.category,
                            priority=grouped_issue.priority,
                            status=grouped_issue.status,
                            similarity_score=max(0.0, min(1.0, similarity)),
                        )
                    ],
                    duplicate_detected=True,
                    grouped_with_complaint_id=grouped_issue.id,
                    reported_by_count=grouped_issue.reported_by_count,
                )

        pdf_matches: list[GuidelineMatch] = []
        if self.pdf_advisor is not None:
            pdf_matches = [
                GuidelineMatch(
                    source=str(doc.metadata.get("source", "municipal.pdf")),
                    section=f"Page {doc.metadata.get('page', '?')}",
                    content=doc.page_content,
                    score=score,
                )
                for doc, score in self.pdf_advisor.retrieve_pdf_documents(
                    query_text, top_k=6, issue_domain=domain
                )
            ]
        markdown_matches = self.rag.retrieve(query_text, top_k=3)
        guideline_matches = sorted(pdf_matches + markdown_matches, key=lambda match: match.score, reverse=True)[:6]
        rag_context = self.rag.format_guidance_summary(guideline_matches)
        if rag_context and analysis_source != "rule-fallback":
            # Give the classifier the domain-specific excerpts for a grounded second pass.
            analysis, grounded_source = self.analyzer(
                title=payload.title, description=payload.description, location=payload.location,
                image_path=payload.image_path, rag_context=rag_context,
            )
            analysis.issue_domain = domain  # type: ignore[assignment]
            analysis.category = ISSUE_DOMAIN_CATEGORY.get(domain, analysis.category)  # type: ignore[assignment]
            analysis.department = ISSUE_DOMAIN_DEPARTMENT.get(domain, analysis.department)
            analysis_source = grounded_source

        department = ISSUE_DOMAIN_DEPARTMENT.get(domain, analysis.department or CATEGORY_DEPARTMENT_MAP.get(
            analysis.category, "General Municipal Grievance Cell"
        ))

        pdf_decision: PDFDecisionOutput | None = None
        if self.pdf_advisor is not None:
            active_model = self.model_selector() if self.model_selector else None
            pdf_decision = self.pdf_advisor.decide_issue_action(
                category=analysis.category,
                priority=analysis.priority,
                title=payload.title,
                description=payload.description,
                location=payload.location,
                ollama_model=active_model,
                issue_domain=domain,
            )

        record: ComplaintRecord = self.db.create_complaint(
            reporter_name=payload.reporter_name,
            reporter_contact=payload.reporter_contact,
            reporter_user_id=reporter_user_id,
            title=payload.title,
            description=payload.description,
            location=payload.location,
            latitude=payload.latitude,
            longitude=payload.longitude,
            image_path=payload.image_path,
            image_assessment=image_assessment,
            category=analysis.category,
            issue_domain=domain,
            priority=analysis.priority,
            department=department,
            ai_summary=analysis.summary,
            recommended_action=(
                pdf_decision.decision_summary
                if pdf_decision is not None
                else analysis.recommended_action
            ),
            rag_guidance=rag_context,
            analysis_source=analysis_source,
            langchain_decision=pdf_decision,
            # RAG recommends eligibility, but an admin must approve the public listing.
            community_eligible=False,
            community_instructions="",
        )

        similar_complaints = self.find_similar(
            query_text=query_text, top_k=3, exclude_id=record.id
        )
        self.vector_store.add_complaint(record)

        return ComplaintSubmissionResponse(
            complaint=record,
            similar_complaints=similar_complaints,
            guideline_matches=guideline_matches,
        )

    def evaluate_pdf_decision(
        self,
        complaint_id: str,
        *,
        category: str | None = None,
        priority: str | None = None,
    ) -> tuple[ComplaintRecord, PDFDecisionOutput] | None:
        """Run LangChain PDF decisioning on an existing complaint after type/priority triage."""
        existing = self.db.get_complaint(complaint_id)
        if existing is None or self.pdf_advisor is None:
            return None

        target_category = category or existing.category
        target_priority = priority or existing.priority
        active_model = self.model_selector() if self.model_selector else None
        decision = self.pdf_advisor.decide_issue_action(
            category=target_category,
            priority=target_priority,
            title=existing.title,
            description=existing.description,
            location=existing.location,
            ollama_model=active_model,
            issue_domain=existing.issue_domain,
        )
        updated = self.db.update_complaint(
            complaint_id,
            status=existing.status,
            category=target_category,
            priority=target_priority,
            langchain_decision=decision,
        )
        if updated is None:
            return None
        return updated, decision


class CivicAgentToolbox:
    """Executable backend tools exposed to the local Ollama agent."""

    def __init__(self, service: CivicService) -> None:
        self.service = service

    def search_complaints(
        self,
        query: str = "",
        category: str = "",
        status: str = "",
        priority: str = "",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search civic complaints stored in SQLite with optional filters."""
        valid_category = category if category in CATEGORIES else None
        valid_status = status if status in STATUSES else None
        valid_priority = priority if priority in PRIORITIES else None
        records = self.service.db.list_complaints(
            query=query or None,
            category=valid_category,
            status=valid_status,
            priority=valid_priority,
            limit=max(1, min(int(limit), 25)),
        )
        return [
            {
                "id": r.id,
                "title": r.title,
                "category": r.category,
                "priority": r.priority,
                "status": r.status,
                "location": r.location,
                "department": r.department,
                "created_at": r.created_at,
            }
            for r in records
        ]

    def find_similar_complaints(
        self, query_text: str, top_k: int = 3
    ) -> list[dict[str, Any]]:
        """Find semantically similar past complaints using Sentence Transformers + FAISS."""
        matches = self.service.find_similar(
            query_text=query_text, top_k=max(1, min(int(top_k), 10))
        )
        return [m.model_dump() for m in matches]

    def get_resolution_guidelines(
        self, issue_description: str, top_k: int = 3
    ) -> list[dict[str, Any]]:
        """Retrieve municipal resolution guidelines and SLAs from the RAG knowledge base."""
        matches = self.service.rag.retrieve(
            issue_description, top_k=max(1, min(int(top_k), 5))
        )
        return [m.model_dump() for m in matches]

    def register_complaint(
        self,
        description: str,
        location: str,
        title: str = "",
        reporter_name: str = "Citizen via AI Assistant",
    ) -> dict[str, Any]:
        """Analyze, validate, register, and index a new civic complaint."""
        payload = ComplaintCreate(
            reporter_name=reporter_name or "Citizen via AI Assistant",
            title=title,
            description=description,
            location=location,
        )
        result = self.service.submit_complaint(payload)
        return {
            "id": result.complaint.id,
            "category": result.complaint.category,
            "priority": result.complaint.priority,
            "status": result.complaint.status,
            "department": result.complaint.department,
            "ai_summary": result.complaint.ai_summary,
            "recommended_action": result.complaint.recommended_action,
            "similar_count": len(result.similar_complaints),
        }

    def update_complaint_status(
        self, complaint_id: str, status: str, admin_notes: str = ""
    ) -> dict[str, Any]:
        """Update the status of an existing civic complaint in SQLite."""
        if status not in STATUSES:
            return {"error": f"Invalid status '{status}'. Must be one of {STATUSES}."}
        updated = self.service.db.update_complaint(
            complaint_id.strip().upper(),
            status=status,
            admin_notes=admin_notes or None,
        )
        if updated is None:
            return {"error": f"Complaint '{complaint_id}' not found."}
        return {
            "id": updated.id,
            "status": updated.status,
            "category": updated.category,
            "priority": updated.priority,
            "admin_notes": updated.admin_notes,
            "updated_at": updated.updated_at,
        }

    def ollama_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI/Ollama-compatible JSON tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_complaints",
                    "description": "Search existing civic complaints in SQLite by keyword, category, status, or priority.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Keyword or complaint ID to search."},
                            "category": {"type": "string", "enum": list(CATEGORIES)},
                            "status": {"type": "string", "enum": list(STATUSES)},
                            "priority": {"type": "string", "enum": list(PRIORITIES)},
                            "limit": {"type": "integer", "default": 10},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_similar_complaints",
                    "description": "Find semantically similar past complaints using FAISS vector similarity.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query_text": {"type": "string", "description": "Issue description and location."},
                            "top_k": {"type": "integer", "default": 3},
                        },
                        "required": ["query_text"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_resolution_guidelines",
                    "description": "Retrieve municipal resolution SOPs, responsible department, and SLA from RAG documents.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "issue_description": {"type": "string", "description": "Civic issue to look up."},
                            "top_k": {"type": "integer", "default": 3},
                        },
                        "required": ["issue_description"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "register_complaint",
                    "description": "Register a new civic complaint with AI categorization, RAG guidance, SQLite storage, and FAISS indexing.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string", "description": "Detailed civic issue description."},
                            "location": {"type": "string", "description": "Street address or landmark."},
                            "title": {"type": "string", "description": "Optional short title."},
                            "reporter_name": {"type": "string", "description": "Name of citizen."},
                        },
                        "required": ["description", "location"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_complaint_status",
                    "description": "Update an existing complaint status (Open, In Progress, Resolved, Rejected) and optional admin notes.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "complaint_id": {"type": "string", "description": "Complaint ID like CIV-1234ABCD."},
                            "status": {"type": "string", "enum": list(STATUSES)},
                            "admin_notes": {"type": "string", "description": "Optional resolution or inspection note."},
                        },
                        "required": ["complaint_id", "status"],
                    },
                },
            },
        ]

    def execute(self, name: str, arguments: dict[str, Any] | str) -> Any:
        """Dispatch a named tool call safely."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}

        dispatch: dict[str, Callable[..., Any]] = {
            "search_complaints": self.search_complaints,
            "find_similar_complaints": self.find_similar_complaints,
            "get_resolution_guidelines": self.get_resolution_guidelines,
            "register_complaint": self.register_complaint,
            "update_complaint_status": self.update_complaint_status,
        }
        fn = dispatch.get(name)
        if fn is None:
            return {"error": f"Unknown tool '{name}'"}
        try:
            return fn(**arguments)
        except Exception as exc:
            return {"error": f"Tool '{name}' failed: {exc}"}
