"""
Document Agent — provides complete document checklists and application procedures.

Handles intents: certificate_application, ration_card_issue, land_record_issue.

Uses Haiku (fast, cheap) since this is structured lookup, not complex reasoning.
"""

import structlog
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import BaseAgent
from app.graph.state import AgentState
from app.models.agents import DocumentOutput

logger = structlog.get_logger()

_SYSTEM = """\
You are an expert on Indian government document requirements and application procedures.

Services you cover:
  Certificates   – Caste (SC/ST/OBC), Income, Domicile/Residence, Character,
                   Senior Citizen, Disability, OBC Non-Creamy Layer
  Vital Records  – Birth, Death, Marriage certificates
  Ration Card    – New application, update (name/address/member add-remove),
                   transfer, duplicate, surrender, e-KYC
  Land Records   – Mutation (Dakhil Kharij), Khatauni/RoR extract,
                   Jamabandi, Fard, Registry certified copy, Intkal
  Other          – Driving licence, PAN, Voter ID if asked

For each service return:
  • Complete mandatory + optional document list with WHERE to get each document
  • Which office to visit (Tehsildar / SDM / District Collectorate / CSC / Online)
  • Online portal URL if available (e-district portals, edistrict.gov.in, serviceonline.gov.in)
  • Application fee
  • Typical processing timeline
  • Step-by-step process (numbered)
  • Common rejection reasons (concrete, not generic)

Rules:
• Be state-aware: requirements vary by state. Use state-specific details when state is known.
• Name exact documents (not "identity proof" — say "Aadhaar Card or Voter ID").
• Portal URLs only when certain they are correct.
• Never invent document requirements.\
"""


class DocumentAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__()
        # Haiku: this is structured lookup, not deep reasoning
        model = ChatGroq(
            model=self.settings.intent_model,
            api_key=self.settings.groq_api_key,
            max_tokens=3000,
        )
        self._structured = model.with_structured_output(DocumentOutput)

    def __call__(self, state: AgentState) -> dict:
        logger.info("document_agent.start", session_id=state.get("session_id"))

        profile = state.get("citizen_profile", {})
        intent = state.get("intent", {})
        messages = state.get("messages", [])
        latest_query = messages[-1].content if messages else ""

        entities = intent.get("entities") or {}
        doc_type = entities.get("document_type") if isinstance(entities, dict) else None
        state_name = profile.get("state") or (
            entities.get("state_mentioned") if isinstance(entities, dict) else None
        )

        try:
            result: DocumentOutput = self._structured.invoke([
                SystemMessage(content=_SYSTEM),
                HumanMessage(content=(
                    f"CITIZEN'S REQUEST: {latest_query}\n\n"
                    f"STATE: {state_name or 'Not specified — use general/common requirements'}\n"
                    f"DISTRICT: {profile.get('district', 'Not specified')}\n"
                    f"CATEGORY: {profile.get('category', 'Not specified')}\n"
                    f"AGE: {profile.get('age', 'Not specified')}\n"
                    + (f"DOCUMENT TYPE DETECTED: {doc_type}\n" if doc_type else "")
                    + f"INTENT: {intent.get('primary_intent', '')}\n\n"
                    "Provide the complete document checklist and step-by-step application process."
                )),
            ])

            logger.info(
                "document_agent.complete",
                service=result.service_name,
                docs=len(result.required_documents),
            )

            return {
                "agent_outputs": {
                    **state.get("agent_outputs", {}),
                    "document": result.model_dump(),
                }
            }

        except Exception as exc:
            logger.error("document_agent.error", error=str(exc))
            return {
                "agent_outputs": {
                    **state.get("agent_outputs", {}),
                    "document": {"error": str(exc)},
                },
                "errors": state.get("errors", []) + [f"document_agent: {exc}"],
            }
