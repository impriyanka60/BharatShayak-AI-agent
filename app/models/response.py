from typing import Optional
from pydantic import BaseModel, Field


class SchemeInfo(BaseModel):
    name: str
    description: str
    eligibility_summary: str
    portal_url: Optional[str] = None


class DocumentItem(BaseModel):
    name: str
    description: Optional[str] = None
    mandatory: bool = True


class ProcessStep(BaseModel):
    step_number: int
    action: str
    details: Optional[str] = None


class StructuredResponse(BaseModel):
    """
    Typed response envelope — used by future Response Synthesizer agent.
    The current ResponseGeneratorAgent returns free-form markdown; this model
    will be used when a dedicated synthesis layer is added.
    """

    summary: str
    eligible_schemes: list[SchemeInfo] = Field(default_factory=list)
    required_documents: list[DocumentItem] = Field(default_factory=list)
    process_steps: list[ProcessStep] = Field(default_factory=list)
    common_mistakes: list[str] = Field(default_factory=list)
    next_action: str
    needs_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list)
    language: str = "en"
