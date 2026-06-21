from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class IntentType(str, Enum):
    SCHEME_DISCOVERY = "scheme_discovery"
    CERTIFICATE_APPLICATION = "certificate_application"
    SUBSIDY_INQUIRY = "subsidy_inquiry"
    SCHOLARSHIP_INQUIRY = "scholarship_inquiry"
    LAND_RECORD_ISSUE = "land_record_issue"
    RATION_CARD_ISSUE = "ration_card_issue"
    PENSION_ISSUE = "pension_issue"
    GRIEVANCE_FILING = "grievance_filing"
    HEALTHCARE_BENEFIT = "healthcare_benefit"
    EMPLOYMENT_PROGRAM = "employment_program"
    GENERAL_GUIDANCE = "general_guidance"
    FOLLOW_UP = "follow_up"
    UNKNOWN = "unknown"


class LifeEvent(str, Enum):
    BIRTH = "birth"
    DEATH = "death"
    MARRIAGE = "marriage"
    JOB_LOSS = "job_loss"
    DISABILITY = "disability"
    FARMING_LOSS = "farming_loss"
    EDUCATION_ADMISSION = "education_admission"


_VALID_INTENTS = {e.value for e in IntentType}
_VALID_EVENTS  = {e.value for e in LifeEvent}


class DetectedEntities(BaseModel):
    scheme_name: Optional[str] = None
    state_mentioned: Optional[str] = None
    document_type: Optional[str] = None
    department: Optional[str] = None


class IntentResult(BaseModel):
    # Use plain str so Groq's tool-call validator doesn't reject non-enum values.
    # Local validators coerce to canonical values or fall back to safe defaults.
    primary_intent: str = Field(default="general_guidance", description="Main intent of the query")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    sub_intents: list[str] = Field(default_factory=list)
    entities: DetectedEntities = Field(default_factory=DetectedEntities)
    requires_more_info: bool = Field(default=False)
    missing_info: list[str] = Field(default_factory=list)
    life_event: Optional[str] = Field(default=None)
    language: str = Field(default="en")
    summary: str = Field(default="")

    @field_validator("primary_intent", mode="before")
    @classmethod
    def validate_intent(cls, v):
        if isinstance(v, str) and v in _VALID_INTENTS:
            return v
        return "general_guidance"

    @field_validator("sub_intents", mode="before")
    @classmethod
    def validate_sub_intents(cls, v):
        if not isinstance(v, list):
            return []
        return [i for i in v if isinstance(i, str) and i in _VALID_INTENTS]

    @field_validator("life_event", mode="before")
    @classmethod
    def validate_life_event(cls, v):
        if v is None:
            return None
        if isinstance(v, str):
            v = v.lower().strip()
            if v in ("none", "null", ""):
                return None
            return v if v in _VALID_EVENTS else None
        return None

    @field_validator("requires_more_info", mode="before")
    @classmethod
    def coerce_bool(cls, v):
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ("true", "1", "yes")
        return bool(v)
