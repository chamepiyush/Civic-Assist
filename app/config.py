"""Application configuration and constants for CivicAssist."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
DATA_DIR = Path(os.getenv("CIVICASSIST_DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = Path(os.getenv("CIVICASSIST_UPLOAD_DIR", DATA_DIR / "uploads"))
FAISS_DIR = Path(os.getenv("CIVICASSIST_FAISS_DIR", DATA_DIR / "faiss_index"))
PDF_FAISS_DIR = Path(os.getenv("CIVICASSIST_PDF_FAISS_DIR", DATA_DIR / "faiss_pdf_index"))
DB_PATH = Path(os.getenv("CIVICASSIST_DB_PATH", DATA_DIR / "civic_assist.db"))
KNOWLEDGE_BASE_DIR = Path(
    os.getenv("CIVICASSIST_KB_DIR", BASE_DIR / "knowledge_base")
)
PDF_KNOWLEDGE_DIR = Path(os.getenv("CIVICASSIST_PDF_DIR", BASE_DIR))

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "")
EMBEDDING_MODEL_NAME = os.getenv(
    "CIVICASSIST_EMBEDDING_MODEL", "all-MiniLM-L6-v2"
)
API_BASE_URL = os.getenv("CIVICASSIST_API_URL", "http://127.0.0.1:8000")

CATEGORIES = (
    "Garbage & Sanitation",
    "Roads & Potholes",
    "Water & Drainage",
    "Streetlights & Electricity",
    "Traffic & Encroachment",
    "Public Spaces & Parks",
    "Public Nuisance & Safety",
    "Other",
)

ISSUE_DOMAIN_PDF_SOURCES = {
    "roads_traffic_pedestrian": ("Guidelines for Pedestrian Facilities.pdf",),
    "water_drainage": ("AMRUT_2.0_Operational_Guidelines.pdf", "Manual on Storm Water Drainage Systems.pdf"),
    "solid_waste_sanitation": ("swachh-bharat-2.pdf", "Solid Waste Management Guidebook.pdf"),
    "air_environment": ("OM_and_Funding_Guidelines.pdf",),
    "public_health_animals": ("Animal Management.pdf",),
    "planning_building": ("Building Governance.pdf",),
}

ISSUE_DOMAIN_CATEGORY = {
    "roads_traffic_pedestrian": "Roads & Potholes",
    "water_drainage": "Water & Drainage",
    "solid_waste_sanitation": "Garbage & Sanitation",
    "air_environment": "Public Nuisance & Safety",
    "public_health_animals": "Public Nuisance & Safety",
    "planning_building": "Public Nuisance & Safety",
}

ISSUE_DOMAIN_DEPARTMENT = {
    "roads_traffic_pedestrian": "Roads, Traffic & Pedestrian Facilities",
    "water_drainage": "Water Supply & Urban Drainage",
    "solid_waste_sanitation": "Solid Waste Management & Sanitation",
    "air_environment": "Environmental Monitoring & Pollution Control",
    "public_health_animals": "Public Health & Animal Management",
    "planning_building": "Urban Planning & Building Governance",
}

PRIORITIES = ("Low", "Medium", "High", "Critical")

STATUSES = ("Open", "In Progress", "Pending Validation", "Resolved", "Rejected")

USER_VALIDATION_STATUSES = (
    "Not Requested",
    "Pending",
    "Verified Solved",
    "Not Solved",
)

ESCALATION_LEVELS = (
    "Level 1 — Junior / Ward Engineer",
    "Level 2 — Deputy Engineer / Addl. Chief Officer",
    "Level 3 — Executive Engineer / Chief Officer",
)

CATEGORY_DEPARTMENT_MAP = {
    "Garbage & Sanitation": "Solid Waste Management (SWM) Division",
    "Roads & Potholes": "Public Works & Road Maintenance Engineering",
    "Water & Drainage": "Water Supply & Sewerage Board",
    "Streetlights & Electricity": "Municipal Electrical & Street Lighting Wing",
    "Traffic & Encroachment": "Traffic Engineering & Civic Enforcement Squad",
    "Public Spaces & Parks": "Horticulture & Civic Property Maintenance",
    "Public Nuisance & Safety": "Civic Compliance & Environmental Health Cell",
    "Other": "General Municipal Grievance Cell",
}


def ensure_directories() -> None:
    """Create runtime data directories if they do not exist."""
    for directory in (DATA_DIR, UPLOAD_DIR, FAISS_DIR, PDF_FAISS_DIR, KNOWLEDGE_BASE_DIR):
        directory.mkdir(parents=True, exist_ok=True)
