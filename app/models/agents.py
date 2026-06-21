"""
Structured output models for each specialist agent.
These are serialised into AgentState.agent_outputs and passed to the
Response Generator for final synthesis.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field


# ── Eligibility Agent ──────────────────────────────────────────────────────────

class CriteriaCheck(BaseModel):
    criterion: str = Field(
        description="Criterion name, e.g. Income, Age, Category, State, Occupation, Document"
    )
    status: Literal["met", "partial", "not_met", "unknown"] = Field(
        description=(
            "met=clearly qualifies, partial=borderline/assumed, "
            "not_met=disqualified, unknown=profile data missing"
        )
    )
    detail: str = Field(
        description="Specific match detail, e.g. 'Income ₹1.8L < ₹2.5L limit'"
    )
    weight: int = Field(
        ge=5, le=40,
        description="Importance of this criterion for this scheme; all weights should sum to ~100",
    )


class SchemeEligibilityItem(BaseModel):
    scheme_name: str
    criteria_checks: list[CriteriaCheck] = Field(default_factory=list)
    match_score: int = Field(
        default=0, ge=0, le=100,
        description="Computed by scoring engine after LLM output — do not set manually",
    )
    eligible: bool
    reason: str
    missing_requirements: list[str] = Field(default_factory=list)
    portal_url: Optional[str] = None
    benefit_amount: Optional[str] = None


class EligibilityOutput(BaseModel):
    eligible_schemes: list[SchemeEligibilityItem] = Field(default_factory=list)
    ineligible_schemes: list[SchemeEligibilityItem] = Field(default_factory=list)
    profile_gaps: list[str] = Field(
        default_factory=list,
        description="Profile fields still needed for a complete eligibility check",
    )
    analysis_summary: str


# ── Scheme Discovery Agent ─────────────────────────────────────────────────────

class DiscoveredScheme(BaseModel):
    name: str
    scheme_type: str = Field(description="central | state | district")
    ministry_or_department: str
    description: str
    benefit: str = Field(description="What the citizen actually receives")
    eligibility_brief: str
    portal_url: Optional[str] = None
    application_mode: str = Field(description="online | offline | both")
    priority_rank: int = Field(
        ge=1, le=3, description="1=highly relevant, 2=relevant, 3=worth checking"
    )


class SchemeDiscoveryOutput(BaseModel):
    schemes: list[DiscoveredScheme] = Field(default_factory=list)
    discovery_summary: str
    note: Optional[str] = Field(
        default=None,
        description="e.g. 'Complete profile needed for more accurate results'",
    )


# ── Document Agent ─────────────────────────────────────────────────────────────

class RequiredDocument(BaseModel):
    name: str
    purpose: str
    where_to_obtain: str
    mandatory: bool = True
    note: Optional[str] = None


class OfficeInfo(BaseModel):
    name: str
    office_type: str = Field(
        description="CSC | Tehsildar | SDM | District Collectorate | Online Portal | Department Office"
    )
    portal_url: Optional[str] = None
    notes: Optional[str] = None


class DocumentOutput(BaseModel):
    service_name: str
    required_documents: list[RequiredDocument] = Field(default_factory=list)
    offices: list[OfficeInfo] = Field(default_factory=list)
    online_available: bool = False
    online_portal_url: Optional[str] = None
    fee: Optional[str] = None
    typical_timeline: str
    process_steps: list[str] = Field(default_factory=list)
    common_rejection_reasons: list[str] = Field(default_factory=list)


# ── Grievance Agent ────────────────────────────────────────────────────────────

class GrievancePortal(BaseModel):
    name: str
    url: str
    scope: str = Field(description="central | state | department-specific")
    best_for: str
    registration_required: bool = True


class GrievanceOutput(BaseModel):
    grievance_category: str
    recommended_portals: list[GrievancePortal] = Field(default_factory=list)
    filing_steps: list[str] = Field(default_factory=list)
    documents_to_attach: list[str] = Field(default_factory=list)
    expected_resolution_days: Optional[str] = None
    escalation_path: list[str] = Field(default_factory=list)
    rti_applicable: bool = False
    rti_guidance: Optional[str] = None
    important_notes: list[str] = Field(default_factory=list)
