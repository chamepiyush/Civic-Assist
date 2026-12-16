"""SQLite persistence layer for civic complaints."""

from __future__ import annotations

import json
import hashlib
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from urllib.parse import urlsplit

from app.config import CATEGORIES, DB_PATH, ESCALATION_LEVELS, PRIORITIES, STATUSES
from app.schemas import (
    ComplaintRecord,
    DashboardStats,
    PDFDecisionOutput,
    WorkflowStepRecord,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class ComplaintDatabase:
    """Thread-safe SQLite repository for civic complaints."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create the complaints table and indexes if they do not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS complaints (
                    id TEXT PRIMARY KEY,
                    reporter_name TEXT NOT NULL,
                    reporter_contact TEXT NOT NULL DEFAULT '',
                    reporter_user_id TEXT,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    location TEXT NOT NULL,
                    latitude REAL,
                    longitude REAL,
                    image_path TEXT,
                    image_assessment_json TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL,
                    issue_domain TEXT NOT NULL DEFAULT 'out_of_scope',
                    priority TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Open',
                    department TEXT NOT NULL,
                    ai_summary TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    rag_guidance TEXT NOT NULL DEFAULT '',
                    analysis_source TEXT NOT NULL DEFAULT 'ollama',
                    admin_notes TEXT NOT NULL DEFAULT '',
                    assigned_workers TEXT NOT NULL DEFAULT '',
                    current_workflow_stage TEXT NOT NULL DEFAULT 'inspect',
                    escalation_level TEXT NOT NULL DEFAULT 'Level 1 — Junior / Ward Engineer',
                    sla_window TEXT NOT NULL DEFAULT '48 hours',
                    langchain_decision_json TEXT NOT NULL DEFAULT '',
                    workflow_json TEXT NOT NULL DEFAULT '[]',
                    user_validation_status TEXT NOT NULL DEFAULT 'Not Requested',
                    user_validation_feedback TEXT NOT NULL DEFAULT '',
                    user_validated_at TEXT,
                    community_eligible INTEGER NOT NULL DEFAULT 0,
                    community_instructions TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(complaints)").fetchall()
            }
            migrations = {
                "assigned_workers": "TEXT NOT NULL DEFAULT ''",
                "current_workflow_stage": "TEXT NOT NULL DEFAULT 'inspect'",
                "escalation_level": "TEXT NOT NULL DEFAULT 'Level 1 — Junior / Ward Engineer'",
                "sla_window": "TEXT NOT NULL DEFAULT '48 hours'",
                "langchain_decision_json": "TEXT NOT NULL DEFAULT ''",
                "workflow_json": "TEXT NOT NULL DEFAULT '[]'",
                "user_validation_status": "TEXT NOT NULL DEFAULT 'Not Requested'",
                "user_validation_feedback": "TEXT NOT NULL DEFAULT ''",
                "user_validated_at": "TEXT",
                "community_eligible": "INTEGER NOT NULL DEFAULT 0",
                "community_instructions": "TEXT NOT NULL DEFAULT ''",
                "issue_domain": "TEXT NOT NULL DEFAULT 'out_of_scope'",
                "image_assessment_json": "TEXT NOT NULL DEFAULT ''",
                "reporter_user_id": "TEXT",
            }
            for col_name, col_def in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE complaints ADD COLUMN {col_name} {col_def}"
                    )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_complaints_category ON complaints(category)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints(status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_complaints_priority ON complaints(priority)"
            )
            conn.execute("""CREATE TABLE IF NOT EXISTS community_submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, complaint_id TEXT NOT NULL UNIQUE,
                contributor TEXT NOT NULL, photo_path TEXT NOT NULL, notes TEXT NOT NULL DEFAULT '',
                contributor_user_id TEXT,
                image_assessment_json TEXT NOT NULL DEFAULT '',
                review_status TEXT NOT NULL DEFAULT 'Pending', created_at TEXT NOT NULL,
                reviewed_at TEXT, credits_awarded INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY(complaint_id) REFERENCES complaints(id))""")
            conn.execute("""CREATE TABLE IF NOT EXISTS duplicate_reports (
                id TEXT PRIMARY KEY,
                issue_id TEXT NOT NULL,
                reporter_key TEXT NOT NULL,
                reporter_name TEXT NOT NULL,
                reporter_contact TEXT NOT NULL DEFAULT '',
                reporter_user_id TEXT,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                location TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                image_path TEXT,
                image_assessment_json TEXT NOT NULL DEFAULT '',
                match_signals_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                UNIQUE(issue_id, reporter_key)
            )""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_duplicate_reports_issue ON duplicate_reports(issue_id)")
            duplicate_cols = {row["name"] for row in conn.execute("PRAGMA table_info(duplicate_reports)").fetchall()}
            if "reporter_user_id" not in duplicate_cols:
                conn.execute("ALTER TABLE duplicate_reports ADD COLUMN reporter_user_id TEXT")
            proof_cols = {row["name"] for row in conn.execute("PRAGMA table_info(community_submissions)").fetchall()}
            if "image_assessment_json" not in proof_cols:
                conn.execute("ALTER TABLE community_submissions ADD COLUMN image_assessment_json TEXT NOT NULL DEFAULT ''")
            if "contributor_user_id" not in proof_cols:
                conn.execute("ALTER TABLE community_submissions ADD COLUMN contributor_user_id TEXT")

    @staticmethod
    def _blueprint_for(
        *,
        category: str,
        priority: str,
        department: str,
        sla_window: str,
        decision: PDFDecisionOutput | None,
    ) -> dict[str, tuple[str, str, str]]:
        if decision and decision.workflow_blueprint:
            return {
                bp.key: (bp.title, bp.owner_role or department, bp.guidance)
                for bp in decision.workflow_blueprint
            }
        return {
            "triage": (
                "Categorized & Prioritized",
                department,
                f"Type: {category} | Priority: {priority} | Target SLA: {sla_window}",
            ),
            "inspect": (
                "Site Inspection",
                department,
                f"Inspect reported site conditions for {category}.",
            ),
            "assign_workers": (
                "Assign Workers & Equipment",
                department,
                f"Assign field crew from {department}.",
            ),
            "execute_fix": (
                "Execute Resolution",
                department,
                "Complete field remediation and log action taken report.",
            ),
            "user_validation": (
                "Citizen Validation (Solved / Not Solved)",
                "Citizen Reporter",
                "Confirm with citizen whether the issue is resolved.",
            ),
        }

    @classmethod
    def _default_workflow(
        cls,
        *,
        status: str,
        category: str,
        priority: str,
        department: str,
        escalation_level: str,
        sla_window: str,
        decision: PDFDecisionOutput | None,
        user_validation_status: str,
        assigned_workers: str,
        created_at: str,
        updated_at: str,
    ) -> tuple[list[WorkflowStepRecord], str]:
        bp = cls._blueprint_for(
            category=category,
            priority=priority,
            department=department,
            sla_window=sla_window,
            decision=decision,
        )

        inspect_state = "in_progress"
        assign_state = "pending"
        exec_state = "pending"
        val_state = "pending"
        stage = "inspect"

        if status == "In Progress":
            inspect_state = "completed"
            assign_state = "completed"
            exec_state = "in_progress"
            stage = "execute_fix"
        elif status == "Pending Validation":
            inspect_state = "completed"
            assign_state = "completed"
            exec_state = "completed"
            val_state = "in_progress"
            stage = "user_validation"
        elif status == "Resolved":
            inspect_state = "completed"
            assign_state = "completed"
            exec_state = "completed"
            val_state = "completed"
            stage = "completed"
        elif status == "Rejected":
            inspect_state = "rejected"
            stage = "rejected"

        if user_validation_status == "Not Solved" and status == "In Progress":
            val_state = "reopened"

        steps = [
            WorkflowStepRecord(
                key="triage",
                title=bp["triage"][0],
                state="completed",
                actor=bp["triage"][1],
                timestamp=created_at,
                note=bp["triage"][2],
            ),
            WorkflowStepRecord(
                key="inspect",
                title=bp["inspect"][0],
                state=inspect_state,  # type: ignore[arg-type]
                actor=bp["inspect"][1],
                timestamp=updated_at if inspect_state != "pending" else "",
                note=bp["inspect"][2],
            ),
            WorkflowStepRecord(
                key="assign_workers",
                title=bp["assign_workers"][0],
                state=assign_state,  # type: ignore[arg-type]
                actor=assigned_workers or bp["assign_workers"][1],
                timestamp=updated_at if assign_state != "pending" else "",
                note=(
                    f"Assigned team: {assigned_workers}"
                    if assigned_workers
                    else bp["assign_workers"][2]
                ),
            ),
            WorkflowStepRecord(
                key="execute_fix",
                title=bp["execute_fix"][0],
                state=exec_state,  # type: ignore[arg-type]
                actor=assigned_workers or bp["execute_fix"][1],
                timestamp=updated_at if exec_state != "pending" else "",
                note=bp["execute_fix"][2],
            ),
            WorkflowStepRecord(
                key="user_validation",
                title=bp["user_validation"][0],
                state=val_state,  # type: ignore[arg-type]
                actor="Citizen Reporter",
                timestamp=updated_at if val_state in ("completed", "reopened", "in_progress") else "",
                note=(
                    "Awaiting citizen confirmation (Solved / Not Solved)"
                    if val_state == "in_progress"
                    else bp["user_validation"][2]
                ),
            ),
        ]
        return steps, stage

    @classmethod
    def _row_to_record(cls, row: sqlite3.Row) -> ComplaintRecord:
        image_path = row["image_path"]
        if image_path:
            parsed_image_url = urlsplit(image_path)
            image_url = (
                image_path
                if parsed_image_url.scheme in {"http", "https"} and parsed_image_url.netloc
                else f"/uploads/{Path(image_path).name}"
            )
        else:
            image_url = None

        keys = set(row.keys())
        decision: PDFDecisionOutput | None = None
        raw_decision = row["langchain_decision_json"] if "langchain_decision_json" in keys else ""
        if raw_decision:
            try:
                decision = PDFDecisionOutput.model_validate_json(raw_decision)
            except Exception:
                decision = None

        escalation_level = (
            row["escalation_level"]
            if "escalation_level" in keys and row["escalation_level"]
            else (decision.escalation_level if decision else ESCALATION_LEVELS[0])
        )
        sla_window = (
            row["sla_window"]
            if "sla_window" in keys and row["sla_window"]
            else (decision.sla_window if decision else "48 hours")
        )
        user_val_status = (
            row["user_validation_status"]
            if "user_validation_status" in keys and row["user_validation_status"]
            else "Not Requested"
        )
        user_val_feedback = (
            row["user_validation_feedback"]
            if "user_validation_feedback" in keys and row["user_validation_feedback"]
            else ""
        )
        user_val_at = row["user_validated_at"] if "user_validated_at" in keys else None
        assigned_workers = (
            row["assigned_workers"] if "assigned_workers" in keys and row["assigned_workers"] else ""
        )
        current_stage = (
            row["current_workflow_stage"]
            if "current_workflow_stage" in keys and row["current_workflow_stage"]
            else "inspect"
        )

        workflow_steps: list[WorkflowStepRecord] = []
        raw_workflow = row["workflow_json"] if "workflow_json" in keys else "[]"
        if raw_workflow and raw_workflow != "[]":
            try:
                parsed = json.loads(raw_workflow)
                workflow_steps = [WorkflowStepRecord.model_validate(item) for item in parsed]
            except Exception:
                workflow_steps = []
        image_assessment = None
        raw_image_assessment = row["image_assessment_json"] if "image_assessment_json" in keys else ""
        if raw_image_assessment:
            try:
                image_assessment = json.loads(raw_image_assessment)
            except json.JSONDecodeError:
                image_assessment = None
        if not workflow_steps:
            workflow_steps, current_stage = cls._default_workflow(
                status=row["status"],
                category=row["category"],
                priority=row["priority"],
                department=row["department"],
                escalation_level=escalation_level,
                sla_window=sla_window,
                decision=decision,
                user_validation_status=user_val_status,
                assigned_workers=assigned_workers,
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )

        return ComplaintRecord(
            id=row["id"],
            reporter_name=row["reporter_name"],
            reporter_contact=row["reporter_contact"],
            title=row["title"],
            description=row["description"],
            location=row["location"],
            latitude=row["latitude"],
            longitude=row["longitude"],
            image_path=image_path,
            image_url=image_url,
            image_assessment=image_assessment,
            category=row["category"],
            issue_domain=row["issue_domain"],
            priority=row["priority"],
            status=row["status"],
            department=row["department"],
            ai_summary=row["ai_summary"],
            recommended_action=row["recommended_action"],
            rag_guidance=row["rag_guidance"],
            analysis_source=row["analysis_source"],
            admin_notes=row["admin_notes"],
            assigned_workers=assigned_workers,
            current_workflow_stage=current_stage,
            escalation_level=escalation_level,
            sla_window=sla_window,
            langchain_decision=decision,
            workflow_steps=workflow_steps,
            user_validation_status=user_val_status,
            user_validation_feedback=user_val_feedback,
            user_validated_at=user_val_at,
            community_eligible=bool(row["community_eligible"]),
            community_instructions=row["community_instructions"],
            reported_by_count=1,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _reporter_key(contact: str) -> str:
        normalized = " ".join((contact or "").casefold().split())
        digits = "".join(character for character in normalized if character.isdigit())
        if len(digits) >= 7 and all(not character.isalpha() for character in normalized):
            normalized = digits
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def _with_report_counts(self, records: list[ComplaintRecord]) -> list[ComplaintRecord]:
        if not records:
            return records
        issue_ids = [record.id for record in records]
        placeholders = ",".join("?" for _ in issue_ids)
        with self._connect() as conn:
            duplicate_rows = conn.execute(
                f"SELECT issue_id, reporter_key FROM duplicate_reports WHERE issue_id IN ({placeholders})",
                issue_ids,
            ).fetchall()
        keys_by_issue: dict[str, set[str]] = {}
        for row in duplicate_rows:
            keys_by_issue.setdefault(row["issue_id"], set()).add(row["reporter_key"])

        return [
            record.model_copy(
                update={
                    "reported_by_count": len(
                        keys_by_issue.get(record.id, set())
                        | ({self._reporter_key(record.reporter_contact)} if record.reporter_contact.strip() else {f"primary:{record.id}"})
                    )
                }
            )
            for record in records
        ]

    def create_complaint(
        self,
        *,
        reporter_name: str,
        reporter_contact: str,
        reporter_user_id: str | None = None,
        title: str,
        description: str,
        location: str,
        latitude: float | None,
        longitude: float | None,
        image_path: str | None,
        image_assessment: dict | None = None,
        category: str,
        issue_domain: str = "out_of_scope",
        priority: str,
        department: str,
        ai_summary: str,
        recommended_action: str,
        rag_guidance: str,
        analysis_source: str,
        status: str = "Open",
        langchain_decision: PDFDecisionOutput | None = None,
        community_eligible: bool | None = None,
        community_instructions: str | None = None,
        complaint_id: str | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        admin_notes: str = "",
        assigned_workers: str = "",
    ) -> ComplaintRecord:
        """Insert a new complaint row and return the persisted record."""
        complaint_id = complaint_id or f"CIV-{uuid.uuid4().hex[:8].upper()}"
        now = _utc_now_iso()
        effective_created_at = created_at or now
        effective_updated_at = updated_at or now
        effective_title = title.strip() or ai_summary[:80]

        escalation_level = (
            langchain_decision.escalation_level
            if langchain_decision
            else ESCALATION_LEVELS[0]
        )
        sla_window = (
            langchain_decision.sla_window if langchain_decision else "48 hours"
        )
        decision_json = (
            langchain_decision.model_dump_json() if langchain_decision else ""
        )
        workflow_steps, current_stage = self._default_workflow(
            status=status,
            category=category,
            priority=priority,
            department=department,
            escalation_level=escalation_level,
            sla_window=sla_window,
            decision=langchain_decision,
            user_validation_status="Not Requested",
            assigned_workers=assigned_workers,
            created_at=effective_created_at,
            updated_at=effective_updated_at,
        )
        workflow_json = json.dumps([s.model_dump() for s in workflow_steps])

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO complaints (
                    id, reporter_name, reporter_contact, reporter_user_id, title, description,
                    location, latitude, longitude, image_path, image_assessment_json, category,
                    priority, status, department, issue_domain, ai_summary,
                    recommended_action, rag_guidance, analysis_source,
                    admin_notes, assigned_workers, current_workflow_stage,
                    escalation_level, sla_window,
                    langchain_decision_json, workflow_json,
                    user_validation_status, user_validation_feedback,
                    community_eligible, community_instructions,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    complaint_id,
                    reporter_name,
                    reporter_contact,
                    reporter_user_id,
                    effective_title,
                    description,
                    location,
                    latitude,
                    longitude,
                    image_path,
                    json.dumps(image_assessment) if image_assessment is not None else "",
                    category,
                    priority,
                    status,
                    department,
                    issue_domain,
                    ai_summary,
                    recommended_action,
                    rag_guidance,
                    analysis_source,
                    admin_notes,
                    assigned_workers,
                    current_stage,
                    escalation_level,
                    sla_window,
                    decision_json,
                    workflow_json,
                    "Not Requested",
                    "",
                    int(bool(community_eligible)),
                    community_instructions or "",
                    effective_created_at,
                    effective_updated_at,
                ),
            )
            row = conn.execute(
                "SELECT * FROM complaints WHERE id = ?", (complaint_id,)
            ).fetchone()
        return self._with_report_counts([self._row_to_record(row)])[0]

    def get_complaint(self, complaint_id: str) -> ComplaintRecord | None:
        """Fetch a single complaint by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM complaints WHERE id = ?", (complaint_id,)
            ).fetchone()
        return self._with_report_counts([self._row_to_record(row)])[0] if row else None

    def list_user_complaints(
        self,
        user_id: str,
        *,
        status: str | None = None,
        query: str | None = None,
        limit: int = 100,
    ) -> list[ComplaintRecord]:
        """List issues reported by this account, including reports grouped as duplicates."""
        clauses = ["(c.reporter_user_id = ? OR EXISTS ("]
        clauses.append(
            "SELECT 1 FROM duplicate_reports d WHERE d.issue_id=c.id AND d.reporter_user_id=?))"
        )
        params: list[object] = [user_id, user_id]
        if status:
            clauses.append("c.status = ?")
            params.append(status)
        if query:
            like = f"%{query.strip()}%"
            clauses.append("(c.id LIKE ? OR c.title LIKE ? OR c.description LIKE ? OR c.location LIKE ?)")
            params.extend([like, like, like, like])
        sql = (
            "SELECT c.* FROM complaints c WHERE "
            + " AND ".join(clauses)
            + " ORDER BY c.created_at DESC LIMIT ?"
        )
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return self._with_report_counts([self._row_to_record(row) for row in rows])

    def user_owns_complaint(self, complaint_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                """SELECT 1 FROM complaints c WHERE c.id=? AND (
                       c.reporter_user_id=? OR EXISTS (
                           SELECT 1 FROM duplicate_reports d
                           WHERE d.issue_id=c.id AND d.reporter_user_id=?
                       ))""",
                (complaint_id, user_id, user_id),
            ).fetchone()
        return row is not None

    def user_can_access_upload(self, filename: str, user_id: str) -> bool:
        """Restrict complaint evidence to its reporter and community-fix evidence to board users."""
        with self._connect() as conn:
            owned_paths = conn.execute(
                "SELECT image_path FROM complaints WHERE reporter_user_id=?",
                (user_id,),
            ).fetchall()
            duplicate_paths = conn.execute(
                "SELECT image_path FROM duplicate_reports WHERE reporter_user_id=?",
                (user_id,),
            ).fetchall()
            community_paths = conn.execute(
                """SELECT s.photo_path FROM community_submissions s
                   JOIN complaints c ON c.id=s.complaint_id
                   WHERE s.contributor_user_id=? OR
                         (c.community_eligible=1 AND c.status IN ('Open','In Progress'))""",
                (user_id,),
            ).fetchall()
        paths = owned_paths + duplicate_paths + community_paths
        return any(path[0] and Path(path[0]).name == filename for path in paths)

    def duplicate_candidates(self, issue_domain: str, limit: int = 250) -> list[ComplaintRecord]:
        """Return active same-domain issues that may match a new report."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT * FROM complaints
                   WHERE issue_domain = ? AND status IN ('Open', 'In Progress', 'Pending Validation')
                   ORDER BY created_at DESC LIMIT ?""",
                (issue_domain, limit),
            ).fetchall()
        return self._with_report_counts([self._row_to_record(row) for row in rows])

    def add_duplicate_report(
        self,
        issue_id: str,
        *,
        reporter_name: str,
        reporter_contact: str,
        reporter_user_id: str | None = None,
        title: str,
        description: str,
        location: str,
        latitude: float | None,
        longitude: float | None,
        image_path: str | None,
        image_assessment: dict | None,
        match_signals: dict,
    ) -> ComplaintRecord | None:
        """Attach a citizen's report to an existing issue instead of creating a queue row."""
        now = _utc_now_iso()
        report_id = uuid.uuid4().hex
        reporter_key = (
            self._reporter_key(reporter_contact)
            if reporter_contact.strip()
            else f"anonymous:{report_id}"
        )
        with self._connect() as conn:
            issue = conn.execute(
                "SELECT reporter_contact,status FROM complaints WHERE id = ?", (issue_id,)
            ).fetchone()
            if not issue or issue["status"] not in {"Open", "In Progress", "Pending Validation"}:
                return None

            primary_contact = issue["reporter_contact"] or ""
            primary_key = self._reporter_key(primary_contact) if primary_contact.strip() else f"primary:{issue_id}"
            if reporter_key != primary_key:
                conn.execute(
                    """INSERT INTO duplicate_reports (
                           id, issue_id, reporter_key, reporter_name, reporter_contact, reporter_user_id,
                           title, description, location, latitude, longitude, image_path,
                           image_assessment_json, match_signals_json, created_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(issue_id, reporter_key) DO UPDATE SET
                           reporter_name = excluded.reporter_name,
                           reporter_contact = excluded.reporter_contact,
                           reporter_user_id = excluded.reporter_user_id,
                           title = excluded.title,
                           description = excluded.description,
                           location = excluded.location,
                           latitude = excluded.latitude,
                           longitude = excluded.longitude,
                           image_path = excluded.image_path,
                           image_assessment_json = excluded.image_assessment_json,
                           match_signals_json = excluded.match_signals_json""",
                    (
                        report_id, issue_id, reporter_key, reporter_name, reporter_contact, reporter_user_id,
                        title, description, location, latitude, longitude, image_path,
                        json.dumps(image_assessment) if image_assessment is not None else "",
                        json.dumps(match_signals), now,
                    ),
                )
        return self.get_complaint(issue_id)

    def list_complaints(
        self,
        *,
        category: str | None = None,
        priority: str | None = None,
        status: str | None = None,
        query: str | None = None,
        limit: int = 100,
    ) -> list[ComplaintRecord]:
        """List complaints ordered newest-first with optional filters."""
        clauses: list[str] = []
        params: list[object] = []

        if category:
            clauses.append("category = ?")
            params.append(category)
        if priority:
            clauses.append("priority = ?")
            params.append(priority)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if query:
            like = f"%{query.strip()}%"
            clauses.append(
                "(id LIKE ? OR title LIKE ? OR description LIKE ? OR location LIKE ? OR ai_summary LIKE ?)"
            )
            params.extend([like, like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM complaints {where_sql} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return self._with_report_counts([self._row_to_record(row) for row in rows])

    def update_complaint(
        self,
        complaint_id: str,
        *,
        status: str,
        category: str | None = None,
        priority: str | None = None,
        admin_notes: str | None = None,
        assigned_workers: str | None = None,
        langchain_decision: PDFDecisionOutput | None = None,
        community_eligible: bool | None = None,
        community_instructions: str | None = None,
    ) -> ComplaintRecord | None:
        """Update administrative fields and problem-specific workflow stages."""
        existing = self.get_complaint(complaint_id)
        if existing is None:
            return None

        new_category = category or existing.category
        new_priority = priority or existing.priority
        new_notes = existing.admin_notes if admin_notes is None else admin_notes
        community_eligible = existing.community_eligible if community_eligible is None else community_eligible
        community_instructions = existing.community_instructions if community_instructions is None else community_instructions.strip()
        new_workers = (
            existing.assigned_workers if assigned_workers is None else assigned_workers.strip()
        )
        now = _utc_now_iso()

        active_decision = langchain_decision or existing.langchain_decision
        escalation_level = (
            langchain_decision.escalation_level
            if langchain_decision
            else existing.escalation_level
        )
        sla_window = (
            langchain_decision.sla_window
            if langchain_decision
            else existing.sla_window
        )
        decision_json = active_decision.model_dump_json() if active_decision else ""

        user_val_status = existing.user_validation_status
        if status == "Pending Validation":
            user_val_status = "Pending"
        elif status == "Resolved" and user_val_status == "Not Requested":
            user_val_status = "Verified Solved"

        bp = self._blueprint_for(
            category=new_category,
            priority=new_priority,
            department=existing.department,
            sla_window=sla_window,
            decision=active_decision,
        )
        old_map = {s.key: s for s in existing.workflow_steps}
        use_fresh_bp = langchain_decision is not None or "inspect" not in old_map

        def _base_step(key: str) -> WorkflowStepRecord:
            if not use_fresh_bp and key in old_map:
                return old_map[key]
            title, owner, guidance = bp[key]
            return WorkflowStepRecord(
                key=key,
                title=title,
                state="pending",
                actor=owner,
                timestamp="",
                note=guidance,
            )

        triage_step = _base_step("triage")
        triage_step.state = "completed"
        triage_step.timestamp = existing.created_at
        triage_step.note = bp["triage"][2]

        inspect_step = _base_step("inspect")
        assign_step = _base_step("assign_workers")
        exec_step = _base_step("execute_fix")
        val_step = _base_step("user_validation")

        if new_workers:
            assign_step.actor = new_workers
            assign_step.note = f"Assigned workers: {new_workers}"

        stage = existing.current_workflow_stage or "inspect"
        if status == "Open":
            if inspect_step.state == "pending":
                inspect_step.state = "in_progress"
                inspect_step.timestamp = inspect_step.timestamp or existing.created_at
            stage = "assign_workers" if inspect_step.state == "completed" else "inspect"
        elif status == "In Progress":
            inspect_step.state = "completed"
            inspect_step.timestamp = inspect_step.timestamp or now
            assign_step.state = "completed"
            assign_step.timestamp = assign_step.timestamp or now
            exec_step.state = "in_progress"
            exec_step.timestamp = now
            if new_workers:
                exec_step.actor = new_workers
            if new_notes:
                exec_step.note = new_notes
            stage = "execute_fix"
        elif status == "Pending Validation":
            inspect_step.state = "completed"
            inspect_step.timestamp = inspect_step.timestamp or now
            assign_step.state = "completed"
            assign_step.timestamp = assign_step.timestamp or now
            exec_step.state = "completed"
            exec_step.timestamp = now
            if new_notes:
                exec_step.note = new_notes
            val_step.state = "in_progress"
            val_step.timestamp = now
            val_step.note = "Awaiting citizen confirmation (Solved / Not Solved)"
            stage = "user_validation"
        elif status == "Resolved":
            inspect_step.state = "completed"
            inspect_step.timestamp = inspect_step.timestamp or now
            assign_step.state = "completed"
            assign_step.timestamp = assign_step.timestamp or now
            exec_step.state = "completed"
            exec_step.timestamp = exec_step.timestamp or now
            if new_notes:
                exec_step.note = new_notes
            val_step.state = "completed"
            val_step.timestamp = now
            val_step.note = existing.user_validation_feedback or "Resolution confirmed"
            stage = "completed"
        elif status == "Rejected":
            inspect_step.state = "rejected"
            inspect_step.timestamp = now
            inspect_step.note = new_notes or "Marked rejected by municipal admin"
            stage = "rejected"

        ordered_steps = [triage_step, inspect_step, assign_step, exec_step, val_step]
        workflow_json = json.dumps([s.model_dump() for s in ordered_steps])

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE complaints
                SET status = ?, category = ?, priority = ?, admin_notes = ?,
                    assigned_workers = ?, current_workflow_stage = ?,
                    escalation_level = ?, sla_window = ?,
                    langchain_decision_json = ?, workflow_json = ?,
                    user_validation_status = ?, community_eligible = ?, community_instructions = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    new_category,
                    new_priority,
                    new_notes,
                    new_workers,
                    stage,
                    escalation_level,
                    sla_window,
                    decision_json,
                    workflow_json,
                    user_val_status,
                    int(community_eligible),
                    community_instructions,
                    now,
                    complaint_id,
                ),
            )
            row = conn.execute(
                "SELECT * FROM complaints WHERE id = ?", (complaint_id,)
            ).fetchone()
        return self._with_report_counts([self._row_to_record(row)])[0] if row else None

    def community_board(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("""SELECT c.id,c.title,c.description,c.location,c.category,c.priority,
                c.community_instructions,c.status,s.review_status,
                COALESCE(u.full_name,s.contributor) AS contributor,s.photo_path,s.notes,s.created_at,
                s.image_assessment_json
                FROM complaints c LEFT JOIN community_submissions s ON s.complaint_id=c.id
                LEFT JOIN users u ON u.id=s.contributor_user_id
                WHERE c.community_eligible=1 AND c.status IN ('Open','In Progress') ORDER BY c.created_at DESC""").fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_assessment = item.pop("image_assessment_json", "")
            try:
                item["image_assessment"] = json.loads(raw_assessment) if raw_assessment else None
            except json.JSONDecodeError:
                item["image_assessment"] = None
            result.append(item)
        return result

    def submit_community_fix(self, complaint_id: str, contributor: str, contributor_user_id: str,
                             photo_path: str, notes: str,
                             image_assessment: dict | None = None) -> bool:
        with self._connect() as conn:
            eligible = conn.execute("SELECT community_eligible FROM complaints WHERE id=?", (complaint_id,)).fetchone()
            previous = conn.execute(
                "SELECT contributor_user_id,review_status FROM community_submissions WHERE complaint_id=?",
                (complaint_id,),
            ).fetchone()
            if not eligible or not eligible[0]:
                return False
            if previous and not (
                previous["contributor_user_id"] == contributor_user_id
                and previous["review_status"] == "Declined"
            ):
                return False
            conn.execute("""INSERT INTO community_submissions
                (complaint_id,contributor,contributor_user_id,photo_path,notes,image_assessment_json,created_at)
                VALUES(?,?,?,?,?,?,?) ON CONFLICT(complaint_id) DO UPDATE SET contributor=excluded.contributor,
                contributor_user_id=excluded.contributor_user_id,
                photo_path=excluded.photo_path,notes=excluded.notes,created_at=excluded.created_at,
                image_assessment_json=excluded.image_assessment_json,
                review_status='Pending',reviewed_at=NULL""",
                (complaint_id, contributor, contributor_user_id, photo_path, notes,
                 json.dumps(image_assessment) if image_assessment is not None else "", _utc_now_iso()))
        return True

    def review_community_fix(self, complaint_id: str, approved: bool) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT review_status FROM community_submissions WHERE complaint_id=?", (complaint_id,)).fetchone()
            if not row or row[0] != "Pending":
                return False
            now = _utc_now_iso()
            conn.execute("UPDATE community_submissions SET review_status=?,reviewed_at=?,credits_awarded=? WHERE complaint_id=?",
                ("Verified" if approved else "Declined", now, 10 if approved else 0, complaint_id))
            if approved:
                conn.execute("UPDATE complaints SET status='Resolved',updated_at=? WHERE id=?", (now, complaint_id))
        return True

    def community_leaderboard(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("""SELECT COALESCE(u.full_name,s.contributor) AS contributor,
                COUNT(*) AS solved,SUM(s.credits_awarded) AS credits
                FROM community_submissions s LEFT JOIN users u ON u.id=s.contributor_user_id
                WHERE s.review_status='Verified'
                GROUP BY COALESCE(s.contributor_user_id,s.contributor)
                ORDER BY credits DESC,solved DESC,contributor LIMIT 50""").fetchall()
        return [dict(row) for row in rows]

    def advance_workflow(
        self,
        complaint_id: str,
        *,
        action: str,
        assigned_workers: str = "",
        notes: str = "",
    ) -> ComplaintRecord | None:
        """Advance an individual step in the problem-specific solving procedure."""
        existing = self.get_complaint(complaint_id)
        if existing is None:
            return None

        now = _utc_now_iso()
        clean_notes = notes.strip()
        clean_workers = assigned_workers.strip() or existing.assigned_workers
        step_map = {s.key: s for s in existing.workflow_steps}

        new_status = existing.status
        new_stage = existing.current_workflow_stage
        new_val_status = existing.user_validation_status
        effective_notes = clean_notes or existing.admin_notes

        if action == "complete_inspection":
            if "inspect" in step_map:
                step_map["inspect"].state = "completed"
                step_map["inspect"].timestamp = now
                if clean_notes:
                    step_map["inspect"].note = clean_notes
            if "assign_workers" in step_map and step_map["assign_workers"].state == "pending":
                step_map["assign_workers"].state = "in_progress"
                step_map["assign_workers"].timestamp = now
            new_stage = "assign_workers"

        elif action == "assign_workers":
            if "inspect" in step_map:
                step_map["inspect"].state = "completed"
                step_map["inspect"].timestamp = step_map["inspect"].timestamp or now
            if "assign_workers" in step_map:
                step_map["assign_workers"].state = "completed"
                step_map["assign_workers"].timestamp = now
                if clean_workers:
                    step_map["assign_workers"].actor = clean_workers
                    step_map["assign_workers"].note = f"Assigned workers: {clean_workers}"
            if "execute_fix" in step_map:
                step_map["execute_fix"].state = "in_progress"
                step_map["execute_fix"].timestamp = now
                if clean_workers:
                    step_map["execute_fix"].actor = clean_workers
                if clean_notes:
                    step_map["execute_fix"].note = clean_notes
            new_status = "In Progress"
            new_stage = "execute_fix"

        elif action == "submit_resolution":
            for key in ("inspect", "assign_workers", "execute_fix"):
                if key in step_map:
                    step_map[key].state = "completed"
                    step_map[key].timestamp = step_map[key].timestamp or now
            if "execute_fix" in step_map and clean_notes:
                step_map["execute_fix"].note = clean_notes
                step_map["execute_fix"].timestamp = now
            if "user_validation" in step_map:
                step_map["user_validation"].state = "in_progress"
                step_map["user_validation"].timestamp = now
                step_map["user_validation"].note = (
                    "Work submitted. Waiting for citizen confirmation (Solved / Not Solved)."
                )
            new_status = "Pending Validation"
            new_val_status = "Pending"
            new_stage = "user_validation"

        ordered_keys = ["triage", "inspect", "assign_workers", "execute_fix", "user_validation"]
        ordered_steps = [step_map[k] for k in ordered_keys if k in step_map]
        workflow_json = json.dumps([s.model_dump() for s in ordered_steps])

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE complaints
                SET status = ?, admin_notes = ?, assigned_workers = ?,
                    current_workflow_stage = ?, workflow_json = ?,
                    user_validation_status = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    new_status,
                    effective_notes,
                    clean_workers,
                    new_stage,
                    workflow_json,
                    new_val_status,
                    now,
                    complaint_id,
                ),
            )
            row = conn.execute(
                "SELECT * FROM complaints WHERE id = ?", (complaint_id,)
            ).fetchone()
        return self._with_report_counts([self._row_to_record(row)])[0] if row else None

    def record_user_validation(
        self,
        complaint_id: str,
        *,
        solved: bool,
        feedback: str = "",
        citizen_name: str = "",
    ) -> ComplaintRecord | None:
        """Record citizen confirmation (solved vs not solved + auto-escalation)."""
        existing = self.get_complaint(complaint_id)
        if existing is None:
            return None

        now = _utc_now_iso()
        actor = citizen_name.strip() or existing.reporter_name
        clean_feedback = feedback.strip()
        step_map = {s.key: s for s in existing.workflow_steps}

        if solved:
            new_status = "Resolved"
            val_status = "Verified Solved"
            new_stage = "completed"
            new_escalation = existing.escalation_level
            if "user_validation" in step_map:
                step_map["user_validation"].state = "completed"
                step_map["user_validation"].actor = actor
                step_map["user_validation"].timestamp = now
                step_map["user_validation"].note = (
                    clean_feedback or "Citizen confirmed issue is solved"
                )
        else:
            new_status = "In Progress"
            val_status = "Not Solved"
            new_stage = "execute_fix"
            try:
                cur_idx = ESCALATION_LEVELS.index(existing.escalation_level)
                new_escalation = ESCALATION_LEVELS[min(cur_idx + 1, len(ESCALATION_LEVELS) - 1)]
            except ValueError:
                new_escalation = ESCALATION_LEVELS[1]

            if "user_validation" in step_map:
                step_map["user_validation"].state = "reopened"
                step_map["user_validation"].actor = actor
                step_map["user_validation"].timestamp = now
                step_map["user_validation"].note = (
                    clean_feedback or "Citizen reported issue still NOT solved"
                )
            if "execute_fix" in step_map:
                step_map["execute_fix"].state = "in_progress"
                step_map["execute_fix"].actor = new_escalation
                step_map["execute_fix"].timestamp = now
                step_map["execute_fix"].note = (
                    f"Reopened & escalated to {new_escalation}: {clean_feedback or 'Issue not resolved'}"
                )

        ordered_keys = ["triage", "inspect", "assign_workers", "execute_fix", "user_validation"]
        ordered_steps = [step_map[k] for k in ordered_keys if k in step_map]
        workflow_json = json.dumps([s.model_dump() for s in ordered_steps])

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE complaints
                SET status = ?, current_workflow_stage = ?, escalation_level = ?,
                    workflow_json = ?, user_validation_status = ?,
                    user_validation_feedback = ?, user_validated_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    new_status,
                    new_stage,
                    new_escalation,
                    workflow_json,
                    val_status,
                    clean_feedback,
                    now,
                    now,
                    complaint_id,
                ),
            )
            row = conn.execute(
                "SELECT * FROM complaints WHERE id = ?", (complaint_id,)
            ).fetchone()
        return self._with_report_counts([self._row_to_record(row)])[0] if row else None

    def get_stats(self) -> DashboardStats:
        """Compute summary counts grouped by status, category, and priority."""
        by_status = {s: 0 for s in STATUSES}
        by_category = {c: 0 for c in CATEGORIES}
        by_priority = {p: 0 for p in PRIORITIES}

        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
            duplicate_report_count = conn.execute(
                "SELECT COUNT(*) FROM duplicate_reports"
            ).fetchone()[0]
            for col, bucket in (
                ("status", by_status),
                ("category", by_category),
                ("priority", by_priority),
            ):
                rows = conn.execute(
                    f"SELECT {col}, COUNT(*) AS cnt FROM complaints GROUP BY {col}"
                ).fetchall()
                for row in rows:
                    bucket[row[0]] = row["cnt"]

        return DashboardStats(
            total=total,
            citizen_reports=total + duplicate_report_count,
            by_status=by_status,
            by_category=by_category,
            by_priority=by_priority,
        )
