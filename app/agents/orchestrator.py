"""
Orchestrator Agent — first node in every turn.

Responsibilities:
  1. Extract citizen profile fields from the latest message (progressive profiling).
  2. Merge new fields into the accumulated profile without clobbering existing data.
  3. Pass control to intent_detection.

Does NOT generate a citizen-facing response — that is the Response Generator's job.
"""

import json
import re
import structlog
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import BaseAgent
from app.graph.state import AgentState
from app.models.citizen import CitizenProfile

logger = structlog.get_logger()

# We deliberately ask for raw JSON text (not tool-use) so Groq's server-side
# schema validator is bypassed. Pydantic handles coercion locally.
_PROFILE_SYSTEM = """You extract citizen profile information from Indian government service queries.

Return ONLY a raw JSON object — no markdown, no explanation, no code fences.
Include ONLY fields that are explicitly stated or clearly implied. Omit absent fields.

Available fields (use exact key names):
  state              : string  — Indian state name
  district           : string  — district name
  age                : integer — numeric age only (omit if not given as a number)
  gender             : string  — "male", "female", or "other"
  annual_income      : string  — e.g. "< 2.5 lakh"
  occupation         : string  — farmer | student | daily_wage_worker | government_employee | self_employed | other
  category           : string  — SC | ST | OBC | General | EWS
  is_student         : boolean — true or false
  has_disability     : boolean — true or false
  disability_type    : string  — only if disability mentioned
  existing_documents : array   — list of document strings the user says they have
  is_bpl             : boolean — true or false (Below Poverty Line)
  family_size        : integer — number of family members

Example output: {"state": "Uttar Pradesh", "age": 65, "occupation": "farmer"}

Do NOT invent values. If nothing is extractable, return: {}"""


def _extract_json(text: str) -> dict:
    """Pull the first {...} block out of a model response."""
    text = text.strip()
    # Strip markdown code fences
    text = re.sub(r"```(?:json)?", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    return {}


class OrchestratorAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__()
        from langchain_groq import ChatGroq
        self.model = ChatGroq(
            model=self.settings.orchestrator_model,
            api_key=self.settings.groq_api_key,
            max_tokens=512,
        )

    def __call__(self, state: AgentState) -> dict:
        logger.info("orchestrator.start", session_id=state.get("session_id"))

        messages = state.get("messages", [])
        if not messages:
            return {"next_agent": "intent_detection"}

        latest = messages[-1].content
        existing_profile = state.get("citizen_profile", {})

        try:
            response = self.model.invoke([
                SystemMessage(content=_PROFILE_SYSTEM),
                HumanMessage(content=(
                    f"Existing profile (already captured — do not re-extract):\n"
                    f"{json.dumps(existing_profile) if existing_profile else '{}'}\n\n"
                    f"New user message:\n{latest}\n\n"
                    "Return only the newly mentioned fields as a JSON object:"
                )),
            ])

            raw = response.content if isinstance(response.content, str) else str(response.content)
            new_fields = _extract_json(raw)

            # Validate + coerce via Pydantic
            parsed = CitizenProfile.model_validate(new_fields)

            # Merge — new non-None values take precedence; existing values preserved
            merged = {**existing_profile}
            for field, value in parsed.model_dump(exclude_none=True).items():
                if value not in (None, [], ""):
                    merged[field] = value

            logger.info("orchestrator.profile_merged", fields=list(merged.keys()))
            return {"citizen_profile": merged, "next_agent": "intent_detection"}

        except Exception as exc:
            logger.warning("orchestrator.parse_failed", error=str(exc))
            return {
                "citizen_profile": existing_profile,
                "next_agent": "intent_detection",
                "errors": state.get("errors", []) + [f"orchestrator: {exc}"],
            }
