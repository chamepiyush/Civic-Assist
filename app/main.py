"""FastAPI backend serving the CivicAssist web portal and REST endpoints."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    CATEGORIES,
    FAISS_DIR,
    FRONTEND_DIR,
    KNOWLEDGE_BASE_DIR,
    PDF_FAISS_DIR,
    PDF_KNOWLEDGE_DIR,
    PRIORITIES,
    STATUSES,
    UPLOAD_DIR,
    ensure_directories,
)
from app.database import ComplaintDatabase
from app.embeddings import Embedder, SentenceTransformerEmbedder
from app.langchain_pdf import LangChainPDFAdvisor
from app.llm_agent import OllamaCivicEngine
from app.rag import ResolutionRAG
from app.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    ComplaintCreate,
    ComplaintRecord,
    ComplaintSubmissionResponse,
    DashboardStats,
    DecisionRunResponse,
    GuidelineMatch,
    RagQueryRequest,
    RagQueryResponse,
    SimilarComplaint,
    StatusUpdateRequest,
    UserValidationRequest,
    WorkflowActionRequest,
)
from app.tools import CivicAgentToolbox, CivicService
from app.vector_store import ComplaintVectorStore
from app.vision import CivicImageAssessor

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


@dataclass
class AppContainer:
    """Dependency container holding initialized application services."""

    db: ComplaintDatabase
    embedder: Embedder
    vector_store: ComplaintVectorStore
    rag: ResolutionRAG
    pdf_advisor: LangChainPDFAdvisor
    llm_engine: OllamaCivicEngine
    service: CivicService
    toolbox: CivicAgentToolbox
    upload_dir: Path
    image_assessor: CivicImageAssessor


def build_container(
    *,
    db_path: Path | str | None = None,
    upload_dir: Path | str | None = None,
    faiss_dir: Path | str | None = None,
    pdf_faiss_dir: Path | str | None = None,
    knowledge_dir: Path | str | None = None,
    pdf_dir: Path | str | None = None,
    embedder: Embedder | None = None,
    llm_engine: OllamaCivicEngine | None = None,
) -> AppContainer:
    """Create and wire all CivicAssist components."""
    ensure_directories()
    resolved_upload_dir = Path(upload_dir) if upload_dir is not None else UPLOAD_DIR
    resolved_upload_dir.mkdir(parents=True, exist_ok=True)

    db = ComplaintDatabase(db_path=db_path)
    active_embedder = embedder or SentenceTransformerEmbedder()
    vector_store = ComplaintVectorStore(
        embedder=active_embedder,
        index_dir=faiss_dir or FAISS_DIR,
    )
    if vector_store.index.ntotal == 0:
        existing_records = db.list_complaints(limit=10000)
        if existing_records:
            vector_store.rebuild(existing_records)

    resolved_kb_dir = Path(knowledge_dir) if knowledge_dir is not None else KNOWLEDGE_BASE_DIR
    rag = ResolutionRAG(
        embedder=active_embedder,
        knowledge_dir=resolved_kb_dir,
    )
    pdf_advisor = LangChainPDFAdvisor(
        embedder=active_embedder,
        pdf_dir=pdf_dir if pdf_dir is not None else PDF_KNOWLEDGE_DIR,
        knowledge_dir=resolved_kb_dir,
        index_dir=pdf_faiss_dir if pdf_faiss_dir is not None else PDF_FAISS_DIR,
    )
    engine = llm_engine or OllamaCivicEngine()
    image_assessor = CivicImageAssessor()
    service = CivicService(
        db=db,
        vector_store=vector_store,
        rag=rag,
        analyzer=engine.analyze_complaint,
        pdf_advisor=pdf_advisor,
        model_selector=lambda: engine.select_model(prefer_vision=False)[0],
        image_assessor=image_assessor,
    )
    toolbox = CivicAgentToolbox(service=service)
    return AppContainer(
        db=db,
        embedder=active_embedder,
        vector_store=vector_store,
        rag=rag,
        pdf_advisor=pdf_advisor,
        llm_engine=engine,
        service=service,
        toolbox=toolbox,
        upload_dir=resolved_upload_dir,
        image_assessor=image_assessor,
    )


def create_app(container: AppContainer | None = None) -> FastAPI:
    """FastAPI application factory."""
    app = FastAPI(
        title="CivicAssist API",
        description="Civic Issue Reporting System powered by FastAPI, Ollama, Pydantic, Sentence Transformers, FAISS, SQLite, RAG, and Agent Tools.",
        version="1.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    state_container = container or build_container()
    app.state.container = state_container
    app.mount(
        "/uploads",
        StaticFiles(directory=str(state_container.upload_dir)),
        name="uploads",
    )
    static_dir = FRONTEND_DIR / "static"
    if static_dir.exists():
        app.mount(
            "/static",
            StaticFiles(directory=str(static_dir)),
            name="static",
        )

    def get_container() -> AppContainer:
        return app.state.container

    @app.get("/", include_in_schema=False)
    def serve_frontend() -> FileResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend bundle not found.")
        return FileResponse(index_path)

    @app.get("/health")
    def health(c: AppContainer = Depends(get_container)) -> dict:
        models = c.llm_engine.list_available_models()
        pdf_stats = c.pdf_advisor.get_index_stats()
        return {
            "status": "ok",
            "ollama_connected": bool(models),
            "ollama_models": models,
            "complaints_count": c.db.get_stats().total,
            "faiss_vectors": c.vector_store.index.ntotal,
            "rag_chunks": len(c.rag.chunks),
            "pdf_count": pdf_stats["pdf_count"],
            "pdf_files": pdf_stats["pdf_files"],
            "pdf_chunks": pdf_stats["pdf_chunks"],
            "vision_model": c.image_assessor.status(),
            "categories": list(CATEGORIES),
            "priorities": list(PRIORITIES),
            "statuses": list(STATUSES),
        }

    @app.get("/vision/status")
    def vision_status(c: AppContainer = Depends(get_container)) -> dict:
        return c.image_assessor.status()

    @app.post("/complaints", response_model=ComplaintSubmissionResponse, status_code=201)
    async def submit_complaint(
        description: str = Form(..., min_length=5, max_length=3000),
        location: str = Form(..., min_length=2, max_length=300),
        title: str = Form(default="", max_length=160),
        reporter_name: str = Form(default="Anonymous Citizen", max_length=100),
        reporter_contact: str = Form(default="", max_length=120),
        latitude: float | None = Form(default=None),
        longitude: float | None = Form(default=None),
        image: UploadFile | None = File(default=None),
        c: AppContainer = Depends(get_container),
    ) -> ComplaintSubmissionResponse:
        saved_image_path: str | None = None
        if image is not None and image.filename:
            suffix = Path(image.filename).suffix.lower() or ".jpg"
            if suffix not in ALLOWED_IMAGE_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported image extension '{suffix}'. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}",
                )
            filename = f"{uuid.uuid4().hex}{suffix}"
            dest = c.upload_dir / filename
            content = await image.read()
            if not content:
                raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
            dest.write_bytes(content)
            saved_image_path = str(dest)

        payload = ComplaintCreate(
            reporter_name=reporter_name.strip() or "Anonymous Citizen",
            reporter_contact=reporter_contact.strip(),
            title=title.strip(),
            description=description.strip(),
            location=location.strip(),
            latitude=latitude,
            longitude=longitude,
            image_path=saved_image_path,
        )
        return c.service.submit_complaint(payload)

    @app.post("/complaints/json", response_model=ComplaintSubmissionResponse, status_code=201)
    def submit_complaint_json(
        payload: ComplaintCreate,
        c: AppContainer = Depends(get_container),
    ) -> ComplaintSubmissionResponse:
        return c.service.submit_complaint(payload)

    @app.get("/complaints", response_model=list[ComplaintRecord])
    def list_complaints(
        category: str | None = Query(default=None),
        priority: str | None = Query(default=None),
        status: str | None = Query(default=None),
        query: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        c: AppContainer = Depends(get_container),
    ) -> list[ComplaintRecord]:
        return c.db.list_complaints(
            category=category or None,
            priority=priority or None,
            status=status or None,
            query=query or None,
            limit=limit,
        )

    @app.get("/complaints/{complaint_id}", response_model=ComplaintRecord)
    def get_complaint(
        complaint_id: str,
        c: AppContainer = Depends(get_container),
    ) -> ComplaintRecord:
        record = c.db.get_complaint(complaint_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Complaint not found.")
        return record

    @app.patch("/complaints/{complaint_id}/status", response_model=ComplaintRecord)
    def update_complaint_status(
        complaint_id: str,
        payload: StatusUpdateRequest,
        c: AppContainer = Depends(get_container),
    ) -> ComplaintRecord:
        existing = c.db.get_complaint(complaint_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Complaint not found.")

        new_decision = None
        type_or_priority_changed = (
            (payload.category is not None and payload.category != existing.category)
            or (payload.priority is not None and payload.priority != existing.priority)
        )
        if payload.re_evaluate_decision or type_or_priority_changed or existing.langchain_decision is None:
            active_model = c.llm_engine.select_model(prefer_vision=False)[0]
            new_decision = c.pdf_advisor.decide_issue_action(
                category=payload.category or existing.category,
                priority=payload.priority or existing.priority,
                title=existing.title,
                description=existing.description,
                location=existing.location,
                ollama_model=active_model,
                issue_domain=existing.issue_domain,
            )

        updated = c.db.update_complaint(
            complaint_id,
            status=payload.status,
            category=payload.category,
            priority=payload.priority,
            admin_notes=payload.admin_notes,
            assigned_workers=payload.assigned_workers,
            langchain_decision=new_decision,
            community_eligible=payload.community_eligible,
            community_instructions=payload.community_instructions,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Complaint not found.")
        return updated

    @app.get("/community/board")
    def community_board(c: AppContainer = Depends(get_container)) -> list[dict]:
        rows = c.db.community_board()
        for row in rows:
            row["photo_url"] = f"/uploads/{Path(row['photo_path']).name}" if row.get("photo_path") else None
            row.pop("photo_path", None)
        return rows

    @app.get("/community/leaderboard")
    def community_leaderboard(c: AppContainer = Depends(get_container)) -> list[dict]:
        return c.db.community_leaderboard()

    @app.post("/community/{complaint_id}/proof")
    async def community_proof(complaint_id: str, contributor: str = Form(..., min_length=2, max_length=100),
                              notes: str = Form(default="", max_length=500), image: UploadFile = File(...),
                              c: AppContainer = Depends(get_container)) -> dict:
        suffix = Path(image.filename or "proof.jpg").suffix.lower()
        if suffix not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Upload a JPG, PNG, WEBP, BMP, or GIF photo.")
        content = await image.read()
        if not content:
            raise HTTPException(status_code=400, detail="The proof photo is empty.")
        dest = c.upload_dir / f"community-{uuid.uuid4().hex}{suffix}"
        dest.write_bytes(content)
        assessment = c.image_assessor.assess(dest)
        if not c.db.submit_community_fix(complaint_id, contributor.strip(), str(dest), notes.strip(), assessment):
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=404, detail="This issue is not open for community fixes.")
        return {"status": "Pending", "message": "Proof submitted for admin review. Credits are awarded after verification.",
                "image_assessment": assessment}

    @app.post("/community/{complaint_id}/review")
    def review_community_proof(complaint_id: str, approved: bool = Form(...), c: AppContainer = Depends(get_container)) -> dict:
        if not c.db.review_community_fix(complaint_id, approved):
            raise HTTPException(status_code=409, detail="No pending proof submission to review.")
        return {"status": "Verified" if approved else "Declined", "credits_awarded": 10 if approved else 0}

    @app.post("/complaints/{complaint_id}/workflow", response_model=ComplaintRecord)
    def advance_complaint_workflow(
        complaint_id: str,
        payload: WorkflowActionRequest,
        c: AppContainer = Depends(get_container),
    ) -> ComplaintRecord:
        updated = c.db.advance_workflow(
            complaint_id,
            action=payload.action,
            assigned_workers=payload.assigned_workers,
            notes=payload.notes,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Complaint not found.")
        return updated

    @app.post("/complaints/{complaint_id}/decision", response_model=DecisionRunResponse)
    def run_langchain_decision(
        complaint_id: str,
        c: AppContainer = Depends(get_container),
    ) -> DecisionRunResponse:
        res = c.service.evaluate_pdf_decision(complaint_id)
        if res is None:
            raise HTTPException(status_code=404, detail="Complaint not found.")
        updated, decision = res
        return DecisionRunResponse(complaint=updated, decision=decision)

    @app.post("/complaints/{complaint_id}/validate", response_model=ComplaintRecord)
    def validate_complaint_resolution(
        complaint_id: str,
        payload: UserValidationRequest,
        c: AppContainer = Depends(get_container),
    ) -> ComplaintRecord:
        updated = c.db.record_user_validation(
            complaint_id,
            solved=payload.solved,
            feedback=payload.feedback,
            citizen_name=payload.citizen_name,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Complaint not found.")
        return updated

    @app.get("/complaints/{complaint_id}/similar", response_model=list[SimilarComplaint])
    def get_similar_complaints(
        complaint_id: str,
        top_k: int = Query(default=3, ge=1, le=10),
        c: AppContainer = Depends(get_container),
    ) -> list[SimilarComplaint]:
        record = c.db.get_complaint(complaint_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Complaint not found.")
        query_text = c.vector_store.build_document_text(
            title=record.title,
            description=record.description,
            location=record.location,
            category=record.category,
        )
        return c.service.find_similar(
            query_text=query_text,
            top_k=top_k,
            exclude_id=record.id,
        )

    @app.get("/stats", response_model=DashboardStats)
    def get_stats(c: AppContainer = Depends(get_container)) -> DashboardStats:
        return c.db.get_stats()

    @app.post("/rag/query", response_model=RagQueryResponse)
    def query_rag(
        payload: RagQueryRequest,
        c: AppContainer = Depends(get_container),
    ) -> RagQueryResponse:
        md_matches = c.rag.retrieve(payload.query, top_k=payload.top_k)
        pdf_docs = c.pdf_advisor.retrieve_pdf_documents(payload.query, top_k=payload.top_k)
        pdf_matches = [
            GuidelineMatch(
                source=str(doc.metadata.get("source", "municipal.pdf")),
                section=f"Page {doc.metadata.get('page', '?')} (LangChain PDF)",
                content=doc.page_content,
                score=score,
            )
            for doc, score in pdf_docs
        ]
        combined: list[GuidelineMatch] = []
        max_len = max(len(md_matches), len(pdf_matches))
        for idx in range(max_len):
            if idx < len(md_matches):
                combined.append(md_matches[idx])
            if idx < len(pdf_matches):
                combined.append(pdf_matches[idx])
        combined = combined[: payload.top_k]
        answer, used_llm = c.llm_engine.answer_rag_query(payload.query, combined)
        return RagQueryResponse(
            query=payload.query,
            answer=answer,
            sources=combined,
            used_llm=used_llm,
        )

    @app.post("/agent/chat", response_model=AgentChatResponse)
    def agent_chat(
        payload: AgentChatRequest,
        c: AppContainer = Depends(get_container),
    ) -> AgentChatResponse:
        return c.llm_engine.run_agent_turn(payload.message, c.toolbox)

    return app


app = create_app()
