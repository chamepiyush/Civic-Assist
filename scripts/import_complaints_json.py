"""Import sample civic complaints from a nested JSON dataset into local CivicAssist."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import ISSUE_DOMAIN_CATEGORY, ISSUE_DOMAIN_DEPARTMENT
from app.main import app


DOMAIN_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("roads_traffic_pedestrian", ("road", "traffic", "pedestrian", "footpath")),
    ("water_drainage", ("water", "drain", "amrut", "storm water")),
    ("solid_waste_sanitation", ("solid waste", "sanitation", "swachh", "garbage")),
    ("air_environment", ("air pollution", "environment", "clean air", "ncap")),
    ("public_health_animals", ("public health", "stray animal", "animal birth", "animal")),
    ("planning_building", ("urban planning", "building", "bye-law", "governance")),
)

STATUS_MAP = {
    "open": "Open",
    "in progress": "In Progress",
    "assigned": "In Progress",
    "under review": "Open",
    "pending validation": "Pending Validation",
    "resolved": "Resolved",
    "rejected": "Rejected",
}


def _domain_for(row: dict) -> str:
    hints = " ".join(
        str(row.get(key, ""))
        for key in ("category", "applicable_guidance")
    ).casefold()
    for domain, markers in DOMAIN_MARKERS:
        if any(marker in hints for marker in markers):
            return domain
    raise ValueError(f"Cannot map complaint {row.get('complaint_id', '(no id)')} to a supported domain.")


def _location_text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if not isinstance(value, dict):
        return "Unknown location"
    parts: list[str] = []
    address = str(value.get("address", "")).strip()
    if address:
        parts.append(address)
    address_folded = address.casefold()
    for key in ("locality", "city"):
        item = str(value.get(key, "")).strip()
        if item and item.casefold() not in address_folded and item.casefold() not in {
            part.casefold() for part in parts
        }:
            parts.append(item)
    return ", ".join(parts) or "Unknown location"


def _evidence_url(value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    candidate = str(value.get("image_url", "")).strip()
    parsed = urlsplit(candidate)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return candidate
    return None


def _created_at(value: object) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    datetime.fromisoformat(text.replace("Z", "+00:00"))
    return text


def import_dataset(dataset_path: Path) -> tuple[int, int]:
    rows = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list):
        raise ValueError("The JSON dataset must contain a list of complaint objects.")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Every dataset entry must be a JSON object.")

    prepared: list[dict] = []
    seen_ids: set[str] = set()
    for row in rows:
        complaint_id = str(row.get("complaint_id", "")).strip()
        if not complaint_id:
            raise ValueError("Each sample must include a complaint_id.")
        if complaint_id in seen_ids:
            raise ValueError(f"Duplicate complaint_id in input: {complaint_id}")
        seen_ids.add(complaint_id)

        title = str(row.get("issue_title", "")).strip()
        description = str(row.get("description", "")).strip()
        if not title or len(description) < 5:
            raise ValueError(f"Complaint {complaint_id} needs a title and description.")

        source_status = str(row.get("status", "Open")).strip()
        status = STATUS_MAP.get(source_status.casefold())
        if status is None:
            raise ValueError(f"Unsupported source status for {complaint_id}: {source_status}")

        domain = _domain_for(row)
        citizen = row.get("citizen") if isinstance(row.get("citizen"), dict) else {}
        location = row.get("location")
        location_text = _location_text(location)
        if isinstance(location, dict):
            latitude = location.get("latitude")
            longitude = location.get("longitude")
        else:
            latitude = longitude = None
        evidence = row.get("evidence")
        evidence_alt = str(evidence.get("image_alt", "")).strip() if isinstance(evidence, dict) else ""

        prepared.append(
            {
                "complaint_id": complaint_id,
                "source_category": str(row.get("category", "")).strip(),
                "guidance_label": str(row.get("applicable_guidance", "")).strip(),
                "source_status": source_status,
                "status": status,
                "domain": domain,
                "category": ISSUE_DOMAIN_CATEGORY[domain],
                "department": ISSUE_DOMAIN_DEPARTMENT[domain],
                "title": title,
                "description": description,
                "location": location_text,
                "latitude": latitude,
                "longitude": longitude,
                "reporter_name": str(citizen.get("name") or "Sample Citizen").strip(),
                "reporter_contact": " | ".join(
                    str(citizen[key]).strip()
                    for key in ("phone", "email")
                    if citizen.get(key)
                ),
                "image_url": _evidence_url(evidence),
                "image_alt": evidence_alt,
                "created_at": _created_at(row.get("created_at")),
            }
        )

    container = app.state.container
    imported = 0
    skipped = 0
    for row in prepared:
        if container.db.get_complaint(row["complaint_id"]) is not None:
            skipped += 1
            continue

        analysis = container.llm_engine.fallback_analyze(
            title=row["title"],
            description=row["description"],
            location=row["location"],
            image_path=None,
        )
        analysis.issue_domain = row["domain"]
        analysis.category = row["category"]
        analysis.department = row["department"]

        decision = container.pdf_advisor.decide_issue_action(
            category=row["category"],
            priority=analysis.priority,
            title=row["title"],
            description=row["description"],
            location=row["location"],
            ollama_model=None,
            issue_domain=row["domain"],
        )
        rag_guidance = "\n\n".join(
            f"{citation.source} (page {citation.page or '?' }): {citation.excerpt}"
            for citation in decision.citations
        )
        admin_notes = (
            "Imported sample record. "
            f"Source category: {row['source_category'] or 'unspecified'}. "
            f"Source status: {row['source_status']}. "
            f"Declared guidance: {row['guidance_label'] or 'unspecified'}."
        )
        if row["image_url"]:
            admin_notes += " Photo evidence is a remote source URL; CNN assessment was not run during import."
        if row["image_alt"]:
            admin_notes += f" Evidence description: {row['image_alt']}"

        record = container.db.create_complaint(
            complaint_id=row["complaint_id"],
            reporter_name=row["reporter_name"],
            reporter_contact=row["reporter_contact"],
            title=row["title"],
            description=row["description"],
            location=row["location"],
            latitude=row["latitude"],
            longitude=row["longitude"],
            image_path=row["image_url"],
            category=row["category"],
            issue_domain=row["domain"],
            priority=analysis.priority,
            department=row["department"],
            ai_summary=analysis.summary,
            recommended_action=decision.decision_summary,
            rag_guidance=rag_guidance,
            analysis_source="sample-import:rule-triage+langchain-pdf",
            status=row["status"],
            langchain_decision=decision,
            community_eligible=False,
            created_at=row["created_at"],
            updated_at=row["created_at"],
            admin_notes=admin_notes,
        )
        container.vector_store.add_complaint(record)
        imported += 1

    return imported, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the JSON complaint dataset")
    args = parser.parse_args()
    imported, skipped = import_dataset(args.dataset)
    print(f"Imported {imported} complaint samples; skipped {skipped} existing IDs.")


if __name__ == "__main__":
    main()
