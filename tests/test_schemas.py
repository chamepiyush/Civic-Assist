"""Tests for Pydantic validation of AI outputs and API payloads."""

import pytest
from pydantic import ValidationError

from app.schemas import ComplaintAnalysis, ComplaintCreate, StatusUpdateRequest


def test_complaint_analysis_validates_allowed_values() -> None:
    model = ComplaintAnalysis(
        category="Garbage & Sanitation",
        priority="High",
        summary="Overflowing garbage bin near market",
        department="Solid Waste Management (SWM) Division",
        recommended_action="Dispatch compactor truck within 12 hours.",
        reasoning="Keywords match solid waste SOP.",
    )
    assert model.category == "Garbage & Sanitation"
    assert model.priority == "High"


def test_complaint_analysis_rejects_invalid_category() -> None:
    with pytest.raises(ValidationError):
        ComplaintAnalysis(
            category="Space Debris",
            priority="High",
            summary="Invalid category test",
            department="None",
            recommended_action="Should fail validation.",
        )


def test_complaint_analysis_rejects_invalid_priority() -> None:
    with pytest.raises(ValidationError):
        ComplaintAnalysis(
            category="Roads & Potholes",
            priority="Extreme",
            summary="Invalid priority test",
            department="Public Works",
            recommended_action="Should fail validation.",
        )


def test_complaint_create_and_status_validation() -> None:
    payload = ComplaintCreate(
        description="Deep pothole near school intersection",
        location="Sector 12 Main Road",
    )
    assert payload.reporter_name == "Anonymous Citizen"

    with pytest.raises(ValidationError):
        StatusUpdateRequest(status="Archived")
