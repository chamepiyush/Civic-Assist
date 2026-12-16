"""Pydantic schemas for request/response contracts and AI output validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ComplaintCategory = Literal[
    "Garbage & Sanitation",
    "Roads & Potholes",
    "Water & Drainage",
    "Streetlights & Electricity",
    "Traffic & Encroachment",
    "Public Spaces & Parks",
    "Public Nuisance & Safety",
    "Other",
]

ComplaintPriority = Literal["Low", "Medium", "High", "Critical"]

ComplaintStatus = Literal["Open", "In Progress", "Pending Validation", "Resolved", "Rejected"]

UserValidationStatus = Literal["Not Requested", "Pending", "Verified Solved", "Not Solved"]
AccountRole = Literal["user", "admin"]
IssueDomain = Literal[
    "roads_traffic_pedestrian", "water_drainage", "solid_waste_sanitation",
    "air_environment", "public_health_animals", "planning_building", "out_of_scope",
]


class ComplaintAnalysis(BaseModel):
    """Validated AI output produced by Ollama (or fallback classifier)."""

    category: ComplaintCategory
    priority: ComplaintPriority
    summary: str = Field(..., min_length=5, max_length=300)
    department: str = Field(..., min_length=2, max_length=120)
    recommended_action: str = Field(..., min_length=5, max_length=500)
    reasoning: str = Field(default="", max_length=500)
    issue_domain: IssueDomain = "out_of_scope"
    assistant_reply: str = Field(default="", max_length=1200)

    @field_validator("summary", "department", "recommended_action", "reasoning", "assistant_reply", mode="before")
    @classmethod
    def _strip_text(cls, value: object) -> str:
        return str(value or "").strip()


class ComplaintCreate(BaseModel):
    """Input payload for programmatic or agent-driven complaint creation."""

    reporter_name: str = Field(default="Anonymous Citizen", min_length=1, max_length=100)
    reporter_contact: str = Field(default="", max_length=120)
    title: str = Field(default="", max_length=160)
    description: str = Field(..., min_length=5, max_length=3000)
    location: str = Field(..., min_length=2, max_length=300)
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    image_path: str | None = Field(default=None, max_length=500)


class CitizenRegistrationRequest(BaseModel):
    """Public registration data; role is deliberately not client-selectable."""

    full_name: str = Field(..., min_length=2, max_length=100)
    email: str = Field(..., min_length=3, max_length=254)
    contact: str = Field(default="", max_length=120)
    password: str = Field(..., min_length=12, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class AuthenticatedAccount(BaseModel):
    id: str
    email: str
    full_name: str
    contact: str = ""
    role: AccountRole


class SimilarComplaint(BaseModel):
    """A past complaint matched via FAISS vector similarity."""

    complaint_id: str
    title: str
    description: str
    location: str
    category: ComplaintCategory
    priority: ComplaintPriority
    status: ComplaintStatus
    similarity_score: float = Field(..., ge=0.0, le=1.0)


class GuidelineMatch(BaseModel):
    """A municipal SOP chunk retrieved from the RAG knowledge base."""

    source: str
    section: str
    content: str
    score: float = Field(..., ge=0.0, le=1.0)


class PDFCitation(BaseModel):
    """A citation extracted from municipal PDF guidelines via LangChain."""

    source: str
    page: int | None = None
    excerpt: str
    score: float = Field(default=0.0, ge=0.0, le=1.0)


class WorkflowStepBlueprint(BaseModel):
    """Problem-specific solving step derived by backend PDF analysis."""

    key: str
    title: str
    owner_role: str = ""
    guidance: str = ""


class PDFDecisionOutput(BaseModel):
    """Structured LangChain decision derived from PDF rules based on issue type and priority."""

    decision_summary: str = Field(..., min_length=5, max_length=1000)
    escalation_level: str = Field(..., min_length=3, max_length=160)
    sla_window: str = Field(..., min_length=2, max_length=160)
    assigned_officer_role: str = Field(..., min_length=2, max_length=160)
    action_steps: list[str] = Field(default_factory=list)
    workflow_blueprint: list[WorkflowStepBlueprint] = Field(default_factory=list)
    citations: list[PDFCitation] = Field(default_factory=list)
    decision_source: str = Field(default="langchain-pdf-retriever")
    community_suitable: bool = False
    community_instructions: str = ""
    community_safety_basis: str = ""


class WorkflowStepRecord(BaseModel):
    """A step in the visible issue-solving workflow timeline."""

    key: str
    title: str
    state: Literal["completed", "in_progress", "pending", "reopened", "rejected"]
    actor: str = ""
    timestamp: str = ""
    note: str = ""


class ComplaintRecord(BaseModel):
    """Full persisted complaint record returned by API endpoints."""

    id: str
    reporter_name: str
    reporter_contact: str
    title: str
    description: str
    location: str
    latitude: float | None = None
    longitude: float | None = None
    image_path: str | None = None
    image_url: str | None = None
    image_assessment: dict | None = None
    category: ComplaintCategory
    issue_domain: IssueDomain = "out_of_scope"
    priority: ComplaintPriority
    status: ComplaintStatus
    department: str
    ai_summary: str
    recommended_action: str
    rag_guidance: str
    analysis_source: str
    admin_notes: str = ""
    assigned_workers: str = ""
    current_workflow_stage: str = "inspect"
    escalation_level: str = "Level 1 — Junior / Ward Engineer"
    sla_window: str = "48 hours"
    langchain_decision: PDFDecisionOutput | None = None
    workflow_steps: list[WorkflowStepRecord] = Field(default_factory=list)
    user_validation_status: UserValidationStatus = "Not Requested"
    user_validation_feedback: str = ""
    user_validated_at: str | None = None
    community_eligible: bool = False
    community_instructions: str = ""
    community_submission: dict | None = None
    reported_by_count: int = Field(default=1, ge=1)
    created_at: str
    updated_at: str


class ComplaintSubmissionResponse(BaseModel):
    """Response returned when a new civic complaint is submitted."""

    complaint: ComplaintRecord | None = None
    in_scope: bool = True
    assistant_reply: str = ""
    similar_complaints: list[SimilarComplaint] = Field(default_factory=list)
    guideline_matches: list[GuidelineMatch] = Field(default_factory=list)
    duplicate_detected: bool = False
    grouped_with_complaint_id: str | None = None
    reported_by_count: int = Field(default=1, ge=1)


class StatusUpdateRequest(BaseModel):
    """Admin payload to update complaint status, category, priority, or notes."""

    status: ComplaintStatus
    category: ComplaintCategory | None = None
    priority: ComplaintPriority | None = None
    admin_notes: str | None = Field(default=None, max_length=1000)
    assigned_workers: str | None = Field(default=None, max_length=200)
    re_evaluate_decision: bool = False
    community_eligible: bool | None = None
    community_instructions: str | None = Field(default=None, max_length=1000)


class WorkflowActionRequest(BaseModel):
    """Admin action advancing a problem-specific issue-solving workflow step."""

    action: Literal["complete_inspection", "assign_workers", "submit_resolution"]
    assigned_workers: str = Field(default="", max_length=200)
    notes: str = Field(default="", max_length=1000)


class UserValidationRequest(BaseModel):
    """Citizen feedback confirming whether the resolved issue is actually solved."""

    solved: bool
    feedback: str = Field(default="", max_length=1000)
    citizen_name: str = Field(default="", max_length=100)


class DecisionRunResponse(BaseModel):
    """Response returned when running or refreshing LangChain PDF decisioning."""

    complaint: ComplaintRecord
    decision: PDFDecisionOutput


class RagQueryRequest(BaseModel):
    """Query payload for the RAG resolution-guideline endpoint."""

    query: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


class RagQueryResponse(BaseModel):
    """Synthesized answer + supporting guideline chunks."""

    query: str
    answer: str
    sources: list[GuidelineMatch] = Field(default_factory=list)
    used_llm: bool = False


class AgentChatRequest(BaseModel):
    """User/admin prompt for the tool-using civic assistant agent."""

    message: str = Field(..., min_length=1, max_length=2000)


class ToolExecutionLog(BaseModel):
    """Record of an agent tool call executed during a turn."""

    tool_name: str
    arguments: dict
    result: dict | list | str


class AgentChatResponse(BaseModel):
    """Agent final response along with traced tool executions."""

    reply: str
    tool_calls: list[ToolExecutionLog] = Field(default_factory=list)
    used_llm: bool = False
    model_used: str = "fallback"


class DashboardStats(BaseModel):
    """Aggregated complaint statistics for the admin dashboard."""

    total: int
    citizen_reports: int = 0
    by_status: dict[str, int]
    by_category: dict[str, int]
    by_priority: dict[str, int]
