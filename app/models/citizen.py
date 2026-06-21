from typing import Optional, Union
from pydantic import BaseModel, Field, field_validator


class CitizenProfile(BaseModel):
    """Progressive citizen profile built from conversation context."""

    state: Optional[str] = Field(None, description="Indian state, e.g. 'Uttar Pradesh'")
    district: Optional[str] = Field(None, description="District within the state")
    # Accept string or int — Groq sometimes emits a string for numeric fields.
    # The validator converts to int; invalid strings become None.
    age: Optional[Union[int, str]] = Field(None, description="Age as an integer, e.g. 35")
    gender: Optional[str] = Field(None, description="male / female / other")
    annual_income: Optional[str] = Field(
        None, description="Income range, e.g. '< 2.5 lakh', '2.5–5 lakh'"
    )
    occupation: Optional[str] = Field(
        None,
        description="e.g. farmer, student, daily_wage_worker, government_employee, self_employed",
    )
    category: Optional[str] = Field(None, description="SC / ST / OBC / General / EWS")
    is_student: Optional[bool] = None
    has_disability: Optional[bool] = None
    disability_type: Optional[str] = None
    # Allow null at the schema level so Groq doesn't reject the tool call.
    existing_documents: Optional[list[str]] = Field(
        default=None,
        description="Documents the citizen already has, e.g. ['Aadhaar', 'Ration Card']",
    )
    is_bpl: Optional[bool] = Field(None, description="Below Poverty Line status")
    family_size: Optional[int] = Field(None, description="Number of family members")

    @field_validator("age", mode="before")
    @classmethod
    def coerce_age(cls, v):
        if v is None:
            return None
        try:
            val = int(str(v).strip())
            return val if 0 <= val <= 120 else None
        except (ValueError, TypeError):
            return None

    @field_validator("existing_documents", mode="before")
    @classmethod
    def coerce_docs(cls, v):
        return v if v is not None else []

    def documents(self) -> list[str]:
        """Always returns a list (never None)."""
        return self.existing_documents or []
