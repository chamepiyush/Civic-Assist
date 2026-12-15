"""LangChain-powered PDF knowledge ingestion, retrieval, and complaint decision engine."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from app.config import (
    CATEGORY_DEPARTMENT_MAP,
    ESCALATION_LEVELS,
    ISSUE_DOMAIN_PDF_SOURCES,
    KNOWLEDGE_BASE_DIR,
    OLLAMA_HOST,
    PDF_FAISS_DIR,
    PDF_KNOWLEDGE_DIR,
)
from app.embeddings import Embedder
from app.schemas import PDFCitation, PDFDecisionOutput, WorkflowStepBlueprint

logger = logging.getLogger(__name__)

_PRIORITY_SLA_MATRIX: dict[str, dict[str, tuple[str, str, str]]] = {
    "Garbage & Sanitation": {
        "Critical": ("4 hours (Level 1 immediate; Level 2: 1 day)", ESCALATION_LEVELS[1], "Deputy Engineer / Sanitation Health Officer"),
        "High": ("12 hours (Level 1: 1 day)", ESCALATION_LEVELS[0], "Ward Sanitation Supervisor / Junior Engineer"),
        "Medium": ("24 hours (Level 1: 2 working days)", ESCALATION_LEVELS[0], "Ward Sanitation Supervisor"),
        "Low": ("48 hours (Level 1: 3 working days)", ESCALATION_LEVELS[0], "Ward Sanitation Supervisor"),
    },
    "Roads & Potholes": {
        "Critical": ("6 hours barricade / 24 hours patch (Level 2 oversight)", ESCALATION_LEVELS[1], "Deputy Engineer (Roads & Public Works)"),
        "High": ("48 hours (Level 1: 2 working days)", ESCALATION_LEVELS[0], "Junior Engineer (Roads)"),
        "Medium": ("5 business days (Level 1: 3 working days)", ESCALATION_LEVELS[0], "Junior Engineer (Roads)"),
        "Low": ("14 business days", ESCALATION_LEVELS[0], "Junior Engineer (Roads)"),
    },
    "Water & Drainage": {
        "Critical": ("4 hours emergency isolation (F18 Level 1-3: 1+1+1 days)", ESCALATION_LEVELS[1], "Water Supply & Sewerage Deputy Engineer"),
        "High": ("12 hours (F18 pressure/drainage SLA: 1-3 days)", ESCALATION_LEVELS[0], "Water Supply & Drainage Junior Engineer"),
        "Medium": ("48 hours (F18 SLA: 3 working days)", ESCALATION_LEVELS[0], "Water Supply & Drainage Junior Engineer"),
        "Low": ("72 hours (F18 Level 1: 3 working days)", ESCALATION_LEVELS[0], "Water Supply Engineer"),
    },
    "Streetlights & Electricity": {
        "Critical": ("2 hours emergency isolation", ESCALATION_LEVELS[1], "Electrical Deputy Engineer"),
        "High": ("24 hours", ESCALATION_LEVELS[0], "Junior Electrical Engineer"),
        "Medium": ("72 hours", ESCALATION_LEVELS[0], "Junior Electrical Engineer"),
        "Low": ("7 days", ESCALATION_LEVELS[0], "Electrical Maintenance Supervisor"),
    },
    "Traffic & Encroachment": {
        "Critical": ("2 hours traffic coordination", ESCALATION_LEVELS[1], "Deputy Traffic & Enforcement Officer"),
        "High": ("12 hours", ESCALATION_LEVELS[0], "Ward Civic Enforcement Inspector"),
        "Medium": ("72 hours", ESCALATION_LEVELS[0], "Ward Civic Enforcement Inspector"),
        "Low": ("10 business days", ESCALATION_LEVELS[0], "Traffic Signage Unit"),
    },
    "Public Spaces & Parks": {
        "Critical": ("3 hours emergency clearance", ESCALATION_LEVELS[1], "Deputy Horticulture Officer"),
        "High": ("12 hours", ESCALATION_LEVELS[0], "Horticulture Supervisor"),
        "Medium": ("5 business days", ESCALATION_LEVELS[0], "Horticulture Supervisor"),
        "Low": ("14 business days", ESCALATION_LEVELS[0], "Park Maintenance Unit"),
    },
    "Public Nuisance & Safety": {
        "Critical": ("4 hours safety barricade & enforcement", ESCALATION_LEVELS[1], "Deputy Environmental Health Officer"),
        "High": ("6 hours inspection", ESCALATION_LEVELS[0], "Civic Compliance Inspector"),
        "Medium": ("24 hours", ESCALATION_LEVELS[0], "Civic Compliance Inspector"),
        "Low": ("72 hours", ESCALATION_LEVELS[0], "Civic Awareness Cell"),
    },
}

_DEFAULT_ACTIONS_BY_CATEGORY: dict[str, list[str]] = {
    "Garbage & Sanitation": [
        "Acknowledge grievance immediately and assign tracking ID per F18 online grievance workflow.",
        "Dispatch ward sanitation team and compactor vehicle to clear accumulated waste.",
        "Sanitize site, document pre/post-clearance photos, and submit closure report for citizen validation.",
    ],
    "Roads & Potholes": [
        "Place safety cones/barricades if pothole or road collapse poses traffic risk.",
        "Inspect sub-base and stormwater drainage before patching with hot-mix/cold-mix asphalt.",
        "Upload repair proof and send to citizen for resolution validation.",
    ],
    "Water & Drainage": [
        "Isolate faulty valve or clear blocked storm-water drain / manhole using jetting machine.",
        "Verify hydraulic flow and check nearby potable water quality per F18 & Storm Water Manual.",
        "Generate action-taken report and request citizen confirmation before final closure.",
    ],
    "Streetlights & Electricity": [
        "Isolate exposed or sparking electrical feeders and secure 5m safety perimeter.",
        "Dispatch ladder van to inspect pole, MCB, timer switch, and luminaire.",
        "Verify night illumination cycle and request user verification.",
    ],
    "Traffic & Encroachment": [
        "Coordinate with traffic enforcement to restore pedestrian/emergency clearance.",
        "Issue statutory removal notice or repair signal/signage.",
        "Record field evidence and trigger user resolution validation.",
    ],
    "Public Spaces & Parks": [
        "Clear hazardous fallen branches or cordon unsafe park equipment.",
        "Complete horticulture/property repair and clean surrounding area.",
        "Submit resolution report for citizen sign-off.",
    ],
    "Public Nuisance & Safety": [
        "Conduct site inspection, barricade uncovered pits, or enforce decibel/safety compliance.",
        "Issue compliance notice and monitor remediation.",
        "Request citizen validation to confirm nuisance is resolved.",
    ],
}


_WORKFLOW_PROFILES: dict[str, dict[str, tuple[str, str, str]]] = {
    "Garbage & Sanitation": {
        "inspect": (
            "Sanitation Spot & Waste Audit",
            "Ward Sanitation Supervisor",
            "Inspect waste volume, check for hazardous/bio-medical waste, and capture pre-clearance condition.",
        ),
        "assign_workers": (
            "Assign Sanitation Workers & Compactor",
            "SWM Dispatch Desk",
            "Deploy ward sanitation crew, loaders, and compactor truck to the reported coordinates.",
        ),
        "execute_fix": (
            "Waste Clearance, Sanitization & Signage",
            "Sanitation Field Crew",
            "Clear solid waste, apply disinfectant/bleaching powder, and install anti-dumping notice if recurring.",
        ),
    },
    "Roads & Potholes": {
        "inspect": (
            "Roadway Hazard & Sub-Base Inspection",
            "Junior Engineer (Roads)",
            "Measure pothole depth, inspect sub-base for water seepage, and place safety cones/barricades.",
        ),
        "assign_workers": (
            "Assign Road Maintenance Crew & Patching Unit",
            "Public Works Dispatch",
            "Assign hot-mix/cold-mix asphalt team, roller/compactor, and traffic safety marshals.",
        ),
        "execute_fix": (
            "Asphalt Patching & Road Grade Compaction",
            "Road Maintenance Crew",
            "Clean loose debris, apply tack coat, patch with asphalt mix, and compact evenly to road grade.",
        ),
    },
    "Water & Drainage": {
        "inspect": (
            "Conduit, Manhole & Pipeline Inspection",
            "Water Supply & Drainage Engineer",
            "Perform visual inspection of storm conduits, manholes, or supply valves to locate silt/blockage or leak.",
        ),
        "assign_workers": (
            "Assign Drainage/Plumbing Crew & Jetting Unit",
            "Water & Sewerage Dispatch",
            "Assign certified plumbers/drainage workers with suction/jetting machine and valve isolation tools.",
        ),
        "execute_fix": (
            "Desilting, Valve/Pipe Repair & Flow Verification",
            "Water & Drainage Field Crew",
            "Isolate faulty valve or desilt storm drain, repair joint/grate, test potable water quality and flow.",
        ),
    },
    "Streetlights & Electricity": {
        "inspect": (
            "Electrical Safety & Feeder Pillar Inspection",
            "Junior Electrical Engineer",
            "Inspect pole ID, feeder pillar, MCB, timer switch, and secure 5m perimeter if wires are exposed.",
        ),
        "assign_workers": (
            "Assign Electrical Technicians & Ladder Van",
            "Street Lighting Wing",
            "Dispatch aerial ladder van with licensed electrical technicians and replacement LED/cable kit.",
        ),
        "execute_fix": (
            "Feeder Repair, Luminaire Fix & Dusk Cycle Test",
            "Electrical Maintenance Crew",
            "Isolate fault, repair cable joint or replace LED driver/luminaire, and verify dusk-to-dawn operation.",
        ),
    },
    "Traffic & Encroachment": {
        "inspect": (
            "Corridor Clearance & Signal Survey",
            "Civic Enforcement Inspector",
            "Assess pedestrian clearance (1.8m minimum), traffic signal fault, or emergency lane obstruction.",
        ),
        "assign_workers": (
            "Assign Enforcement Squad & Traffic Technicians",
            "Traffic Enforcement Desk",
            "Assign civic enforcement squad, towing unit, or signal controller technician with traffic police liaison.",
        ),
        "execute_fix": (
            "Obstruction Removal, Notice & Signal Restoration",
            "Traffic Enforcement Crew",
            "Issue statutory notice or tow obstructing vehicles, repair signal/signage, and verify clear flow.",
        ),
    },
    "Public Spaces & Parks": {
        "inspect": (
            "Park Safety & Arboriculture Assessment",
            "Horticulture Supervisor",
            "Assess fallen branches near power lines, open burning hazard, or damaged park benches/play equipment.",
        ),
        "assign_workers": (
            "Assign Horticulture & Property Repair Crew",
            "Horticulture Maintenance Desk",
            "Assign tree-trimming safety crew (chainsaw/harness) or park carpentry/masonry repair workers.",
        ),
        "execute_fix": (
            "Hazard Clearance, Equipment Repair & Cleanup",
            "Horticulture Field Crew",
            "Prune/clear fallen trees, extinguish burning/fine violators, repair park furniture, and clean site.",
        ),
    },
    "Public Nuisance & Safety": {
        "inspect": (
            "Site Compliance & Safety Audit",
            "Civic Compliance Inspector",
            "Inspect uncovered pits/excavations, measure decibel levels, or evaluate stray/environmental hazard.",
        ),
        "assign_workers": (
            "Assign Compliance Officers & Safety/Welfare Unit",
            "Environmental Health Cell",
            "Deploy compliance officer with barricading crew, noise enforcement team, or humane animal welfare unit.",
        ),
        "execute_fix": (
            "Hazard Barricading, Statutory Notice & Remediation",
            "Compliance Field Team",
            "Barricade unsafe excavations, issue statutory warning/stop-work notice, and confirm hazard neutralized.",
        ),
    },
}


class _LLMDecisionSchema(BaseModel):
    """Structured output schema used with LangChain ChatOllama."""

    decision_summary: str = Field(..., min_length=10, max_length=900)
    escalation_level: str = Field(..., min_length=3, max_length=150)
    sla_window: str = Field(..., min_length=2, max_length=150)
    assigned_officer_role: str = Field(..., min_length=2, max_length=150)
    action_steps: list[str] = Field(default_factory=list)
    inspection_step_title: str = Field(default="")
    inspection_guidance: str = Field(default="")
    worker_assignment_title: str = Field(default="")
    worker_assignment_guidance: str = Field(default="")
    execution_step_title: str = Field(default="")
    execution_guidance: str = Field(default="")
    community_suitable: bool = Field(default=False)
    community_instructions: str = Field(default="")
    community_safety_basis: str = Field(default="")


class CivicLangChainEmbeddings(Embeddings):
    """LangChain Embeddings adapter delegating to CivicAssist's Embedder."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.embedder.encode(texts)
        return [row.tolist() for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embedder.encode([text])
        return vectors[0].tolist()


class LangChainPDFAdvisor:
    """Loads municipal PDFs with LangChain, indexes them in FAISS, and decides actions."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        pdf_dir: Path | str | None = None,
        knowledge_dir: Path | str | None = None,
        index_dir: Path | str | None = None,
        ollama_host: str = OLLAMA_HOST,
    ) -> None:
        self.embedder = embedder
        self.lc_embeddings = CivicLangChainEmbeddings(embedder)
        self.pdf_dir = Path(pdf_dir) if pdf_dir is not None else PDF_KNOWLEDGE_DIR
        self.knowledge_dir = (
            Path(knowledge_dir) if knowledge_dir is not None else KNOWLEDGE_BASE_DIR
        )
        self.index_dir = Path(index_dir) if index_dir is not None else PDF_FAISS_DIR
        self.ollama_host = ollama_host
        self.vectorstore: FAISS | None = None
        self.pdf_files: list[str] = []
        self.chunk_count: int = 0
        self.reload()

    def _discover_pdf_paths(self) -> list[Path]:
        seen: set[Path] = set()
        pdfs: list[Path] = []
        for directory in (self.pdf_dir, self.knowledge_dir):
            if directory.exists():
                for path in sorted(directory.glob("*.pdf")):
                    resolved = path.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        pdfs.append(path)
        return pdfs

    def _build_manifest(self, pdf_paths: list[Path]) -> list[dict[str, Any]]:
        return [
            {
                "name": p.name,
                "size": p.stat().st_size,
                "mtime_ns": p.stat().st_mtime_ns,
                "dim": self.embedder.dimension,
                "embedder": type(self.embedder).__name__,
            }
            for p in pdf_paths
        ]

    def _manifest_path(self) -> Path:
        return self.index_dir / "pdf_manifest.json"

    def reload(self) -> None:
        """Load cached LangChain FAISS PDF index or rebuild from PDF documents."""
        pdf_paths = self._discover_pdf_paths()
        self.pdf_files = [p.name for p in pdf_paths]
        manifest = self._build_manifest(pdf_paths)
        manifest_path = self._manifest_path()

        if (
            pdf_paths
            and manifest_path.exists()
            and (self.index_dir / "index.faiss").exists()
        ):
            try:
                saved = json.loads(manifest_path.read_text(encoding="utf-8"))
                if saved == manifest:
                    self.vectorstore = FAISS.load_local(
                        str(self.index_dir),
                        self.lc_embeddings,
                        allow_dangerous_deserialization=True,
                    )
                    self.chunk_count = int(self.vectorstore.index.ntotal)
                    return
            except Exception as exc:
                logger.warning("Could not load cached LangChain PDF index: %s", exc)

        if not pdf_paths:
            self.vectorstore = None
            self.chunk_count = 0
            return

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=900,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        raw_docs: list[Document] = []
        for pdf_path in pdf_paths:
            try:
                loader = PyPDFLoader(str(pdf_path))
                pages = loader.load()
                for page_doc in pages:
                    text = (page_doc.page_content or "").strip()
                    if len(text) < 25:
                        continue
                    page_num = page_doc.metadata.get("page")
                    page_doc.metadata = {
                        "source": pdf_path.name,
                        "page": int(page_num) + 1 if page_num is not None else 1,
                    }
                    raw_docs.append(page_doc)
            except Exception as exc:
                logger.warning("Failed to parse PDF '%s': %s", pdf_path.name, exc)

        if not raw_docs:
            self.vectorstore = None
            self.chunk_count = 0
            return

        chunks = splitter.split_documents(raw_docs)
        self.vectorstore = FAISS.from_documents(chunks, self.lc_embeddings)
        self.chunk_count = len(chunks)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(str(self.index_dir))
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def retrieve_pdf_documents(
        self,
        query: str,
        *,
        top_k: int = 4,
        issue_domain: str | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve relevant PDF chunks using LangChain FAISS retriever."""
        if self.vectorstore is None or self.chunk_count == 0:
            return []

        allowed_sources = ISSUE_DOMAIN_PDF_SOURCES.get(issue_domain or "")
        search_filter = {"source": {"$in": list(allowed_sources)}} if allowed_sources else None
        raw_results = self.vectorstore.similarity_search_with_score(
            query, k=top_k, filter=search_filter
        )
        normalized: list[tuple[Document, float]] = []
        for doc, distance in raw_results:
            # L2 squared distance for unit vectors is in [0, 4]; map smoothly to [0, 1].
            score = max(0.0, min(1.0, 1.0 - (float(distance) / 2.0)))
            normalized.append((doc, round(score, 4)))
        return normalized

    @staticmethod
    def _sla_and_escalation(category: str, priority: str) -> tuple[str, str, str]:
        cat_map = _PRIORITY_SLA_MATRIX.get(category)
        if cat_map and priority in cat_map:
            return cat_map[priority]
        if priority == "Critical":
            return (
                "4 hours immediate response (Level 2 escalation)",
                ESCALATION_LEVELS[1],
                "Deputy Municipal Officer",
            )
        if priority == "High":
            return ("12 hours (Level 1: 1-2 working days)", ESCALATION_LEVELS[0], "Ward Junior Engineer")
        if priority == "Low":
            return ("72 hours (Level 1: 3 working days)", ESCALATION_LEVELS[0], "Ward Field Inspector")
        return ("24-48 hours (Level 1: 3 working days)", ESCALATION_LEVELS[0], "Ward Junior Engineer")

    @staticmethod
    def _clean_excerpt(text: str, max_len: int = 260) -> str:
        collapsed = " ".join(text.split())
        if len(collapsed) <= max_len:
            return collapsed
        return collapsed[: max_len - 3].rstrip() + "..."

    @staticmethod
    def build_workflow_blueprint(
        *,
        category: str,
        priority: str,
        department: str,
        officer_role: str,
        sla_window: str,
        title: str = "",
        description: str = "",
        llm_overrides: _LLMDecisionSchema | None = None,
    ) -> list[WorkflowStepBlueprint]:
        """Generate a problem-specific solving procedure blueprint grounded in PDF policies."""
        profile = _WORKFLOW_PROFILES.get(category)
        if profile:
            insp_title, insp_owner, insp_guidance = profile["inspect"]
            asgn_title, asgn_owner, asgn_guidance = profile["assign_workers"]
            exec_title, exec_owner, exec_guidance = profile["execute_fix"]
        else:
            insp_title = "Municipal Site Inspection"
            insp_owner = officer_role
            insp_guidance = f"Inspect site conditions and verify issue scope for {category}."
            asgn_title = "Assign Department Workers"
            asgn_owner = department
            asgn_guidance = f"Assign qualified field workers from {department} under {sla_window}."
            exec_title = "Execute Resolution & Submit Report"
            exec_owner = department
            exec_guidance = "Complete corrective repair/cleanup and record post-resolution report."

        combined = f"{title} {description}".lower()
        if priority == "Critical":
            insp_title = f"Urgent Safety Barricade & {insp_title}"
            insp_guidance = f"CRITICAL SLA ({sla_window}): Secure immediate public safety perimeter first. {insp_guidance}"

        if category == "Water & Drainage" and any(k in combined for k in ("storm", "flood", "waterlog", "drain")):
            insp_title = "Storm Water Drain & Manhole Inspection"
            exec_title = "Drain Desilting, Grate Clearing & Flow Test"
        elif category == "Water & Drainage" and any(k in combined for k in ("pipe", "leak", "meter", "pressure", "water quality")):
            insp_title = "Water Pipeline, Pressure & Quality Inspection"
            exec_title = "Valve Isolation, Pipe/Meter Repair & Quality Check"

        if llm_overrides is not None:
            if llm_overrides.inspection_step_title.strip():
                insp_title = llm_overrides.inspection_step_title.strip()
            if llm_overrides.inspection_guidance.strip():
                insp_guidance = llm_overrides.inspection_guidance.strip()
            if llm_overrides.worker_assignment_title.strip():
                asgn_title = llm_overrides.worker_assignment_title.strip()
            if llm_overrides.worker_assignment_guidance.strip():
                asgn_guidance = llm_overrides.worker_assignment_guidance.strip()
            if llm_overrides.execution_step_title.strip():
                exec_title = llm_overrides.execution_step_title.strip()
            if llm_overrides.execution_guidance.strip():
                exec_guidance = llm_overrides.execution_guidance.strip()

        return [
            WorkflowStepBlueprint(
                key="triage",
                title="Categorized & Prioritized",
                owner_role=department,
                guidance=f"Classified as {category} ({priority} priority) · Target SLA: {sla_window}.",
            ),
            WorkflowStepBlueprint(
                key="inspect",
                title=insp_title,
                owner_role=insp_owner,
                guidance=insp_guidance,
            ),
            WorkflowStepBlueprint(
                key="assign_workers",
                title=asgn_title,
                owner_role=asgn_owner,
                guidance=asgn_guidance,
            ),
            WorkflowStepBlueprint(
                key="execute_fix",
                title=exec_title,
                owner_role=exec_owner,
                guidance=exec_guidance,
            ),
            WorkflowStepBlueprint(
                key="user_validation",
                title="Citizen Validation (Solved / Not Solved)",
                owner_role="Citizen Reporter",
                guidance="Confirm with the citizen whether the issue is resolved; reopen and escalate if not solved.",
            ),
        ]

    def decide_issue_action(
        self,
        *,
        category: str,
        priority: str,
        title: str,
        description: str,
        location: str,
        ollama_model: str | None = None,
        issue_domain: str | None = None,
    ) -> PDFDecisionOutput:
        """Use LangChain + PDF knowledge base to decide SLA, escalation, and actions."""
        sla_window, escalation_level, officer_role = self._sla_and_escalation(
            category, priority
        )
        department = CATEGORY_DEPARTMENT_MAP.get(
            category, "General Municipal Grievance Cell"
        )

        search_query = (
            f"Municipal grievance handling workflow escalation SLA and resolution steps for "
            f"category {category}, priority {priority}: {title}. {description}"
        )
        retrieved = self.retrieve_pdf_documents(search_query, top_k=6, issue_domain=issue_domain)
        citations = [
            PDFCitation(
                source=str(doc.metadata.get("source", "municipal.pdf")),
                page=doc.metadata.get("page"),
                excerpt=self._clean_excerpt(doc.page_content),
                score=score,
            )
            for doc, score in retrieved
        ]

        default_steps = list(
            _DEFAULT_ACTIONS_BY_CATEGORY.get(
                category,
                [
                    "Acknowledge complaint and register tracking ID in municipal portal.",
                    f"Route to {department} under {escalation_level} within {sla_window}.",
                    "Document resolution action report and request citizen verification.",
                ],
            )
        )

        if ollama_model and retrieved:
            try:
                from langchain_ollama import ChatOllama

                context_text = "\n\n".join(
                    f"[Source: {doc.metadata.get('source')} | Page {doc.metadata.get('page')}]\n{doc.page_content}"
                    for doc, _ in retrieved
                )
                prompt = ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "You are a Municipal Grievance Decision Engine powered by official PDF manuals. "
                            "You are a municipal issue triage and RAG decision engine. Treat retrieved official PDF text as the source of truth. "
                            "Summarize applicable resolution steps and do not invent requirements, SLAs, or permissions absent from the excerpts. "
                            "Assess community_suitable conservatively: true only if the retrieved guidance supports a simple, low-risk task an adult resident can do without municipal equipment, entering traffic, touching electrical infrastructure, opening drains, handling animals, hazardous waste, sewage, chemicals, heights, or construction. "
                            "Only low or medium priority issues can be community_suitable. If evidence or safety is uncertain, set it false and leave community_instructions empty. "
                            "When true, give short safe instructions, PPE/stop conditions, and explain what proof photo is needed. "
                            "Use citations as the evidence; do not suggest a citizen perform regulated or dangerous work.",
                        ),
                        (
                            "human",
                            "Category: {category}\n"
                            "Priority: {priority}\n"
                            "Department: {department}\n"
                            "Location: {location}\n"
                            "Title: {title}\n"
                            "Description: {description}\n"
                            "Baseline SLA: {sla_window}\n"
                            "Baseline Escalation: {escalation_level}\n\n"
                            "Retrieved PDF Excerpts (cite only these sources):\n{context_text}",
                        ),
                    ]
                )
                llm = ChatOllama(
                    model=ollama_model,
                    base_url=self.ollama_host,
                    temperature=0.1,
                ).with_structured_output(_LLMDecisionSchema)
                chain = prompt | llm
                result = chain.invoke(
                    {
                        "category": category,
                        "priority": priority,
                        "department": department,
                        "location": location,
                        "title": title or description[:80],
                        "description": description,
                        "sla_window": sla_window,
                        "escalation_level": escalation_level,
                        "context_text": context_text,
                    }
                )
                blueprint = self.build_workflow_blueprint(
                    category=category,
                    priority=priority,
                    department=department,
                    officer_role=result.assigned_officer_role or officer_role,
                    sla_window=result.sla_window or sla_window,
                    title=title,
                    description=description,
                    llm_overrides=result,
                )
                return PDFDecisionOutput(
                    decision_summary=result.decision_summary,
                    escalation_level=result.escalation_level or escalation_level,
                    sla_window=result.sla_window or sla_window,
                    assigned_officer_role=result.assigned_officer_role or officer_role,
                    action_steps=result.action_steps or default_steps,
                    workflow_blueprint=blueprint,
                    citations=citations,
                    decision_source=f"langchain-ollama:{ollama_model}",
                    community_suitable=self._community_allowed(
                        category=category, priority=priority, description=description,
                        retrieved=retrieved, suggested=result.community_suitable,
                    ),
                    community_instructions=(result.community_instructions.strip()[:1000]
                        if self._community_allowed(category=category, priority=priority, description=description,
                            retrieved=retrieved, suggested=result.community_suitable) else ""),
                    community_safety_basis=result.community_safety_basis.strip()[:500],
                )
            except Exception as exc:
                logger.warning(
                    "LangChain ChatOllama decision failed (%s), using PDF retriever synthesis: %s",
                    ollama_model,
                    exc,
                )

        cited_sources = ", ".join(
            dict.fromkeys(
                f"{c.source} (p.{c.page})" if c.page else c.source for c in citations
            )
        )
        if citations:
            decision_summary = (
                f"Classified as {category} ({priority} priority). Per municipal PDF guidelines "
                f"[{cited_sources}], route to {officer_role} ({department}) under {escalation_level} "
                f"with target SLA of {sla_window}. Issue Action Taken Report and obtain citizen validation before closure."
            )
        else:
            decision_summary = (
                f"Classified as {category} ({priority} priority). Route to {officer_role} ({department}) "
                f"under {escalation_level} with target SLA of {sla_window} and obtain citizen validation upon completion."
            )

        blueprint = self.build_workflow_blueprint(
            category=category,
            priority=priority,
            department=department,
            officer_role=officer_role,
            sla_window=sla_window,
            title=title,
            description=description,
        )
        return PDFDecisionOutput(
            decision_summary=decision_summary,
            escalation_level=escalation_level,
            sla_window=sla_window,
            assigned_officer_role=officer_role,
            action_steps=default_steps,
            workflow_blueprint=blueprint,
            citations=citations,
            decision_source="langchain-pdf-retriever",
            community_suitable=False,
            community_instructions="",
            community_safety_basis="No model-backed safety assessment was available; admin review is required.",
        )

    @staticmethod
    def _community_allowed(*, category: str, priority: str, description: str,
                           retrieved: list[tuple[Document, float]], suggested: bool) -> bool:
        """Apply hard safety limits on top of the RAG model's conservative recommendation."""
        if not suggested or priority not in {"Low", "Medium"}:
            return False
        safe_categories = {"Garbage & Sanitation", "Public Spaces & Parks"}
        if category not in safe_categories:
            return False
        danger_terms = ("sewage", "manhole", "drain", "electric", "wire", "chemical", "bio-medical",
                        "medical waste", "animal", "dog", "construction", "pothole", "traffic", "height",
                        "flood", "contaminated", "sharp", "needle", "fire", "hazardous")
        if any(term in description.lower() for term in danger_terms):
            return False
        # A recommendation must be anchored by a relevant municipal PDF passage.
        return bool(retrieved and retrieved[0][1] >= 0.12)

    def get_index_stats(self) -> dict[str, Any]:
        """Return summary metadata of indexed PDF documents and chunks."""
        return {
            "pdf_files": list(self.pdf_files),
            "pdf_count": len(self.pdf_files),
            "pdf_chunks": self.chunk_count,
        }
