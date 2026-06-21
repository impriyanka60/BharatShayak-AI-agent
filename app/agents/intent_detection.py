"""
Intent Detection Agent — classifies the citizen's query into a structured IntentResult.

Uses claude-haiku (fast, cheap) with structured output via tool_use under the hood.
Prompt caching is applied to the static system prompt for reduced latency on subsequent calls.
"""

import structlog
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import BaseAgent
from app.graph.state import AgentState
from app.models.intent import IntentResult

logger = structlog.get_logger()

_INTENT_SYSTEM = """You are an expert classifier for Indian government service queries.

Classify the user's query into one intent type:
  scheme_discovery        – find applicable government programs/schemes
  certificate_application – apply for caste / income / domicile / birth / death / marriage certificate
  subsidy_inquiry         – LPG, agricultural, housing, electricity subsidy questions
  scholarship_inquiry     – pre-matric, post-matric, national scholarship queries
  land_record_issue       – Khatauni, Jamabandi, mutation, registry issues
  ration_card_issue       – ration card apply / update / transfer / lost
  pension_issue           – old age / widow / disability pension queries
  grievance_filing        – file a complaint, RTI, CPGRAMS
  healthcare_benefit      – Ayushman Bharat, CGHS, state health schemes
  employment_program      – MGNREGS, PM Mudra, Skill India, job card
  general_guidance        – general government information
  follow_up               – follow-up on a previous response in this conversation
  unknown                 – cannot determine

Also detect:
  - Life events: birth | death | marriage | job_loss | disability | farming_loss | education_admission
  - Language: "en" (English) or "hi" (Hindi / Hinglish)
  - Missing citizen profile fields needed to give a complete answer
  - Secondary intents if the query spans multiple topics

Be precise. Use the full conversation context when classifying."""


class IntentDetectionAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__()  # settings loaded in BaseAgent.__init__
        # Re-initialise with the cheaper intent model
        from langchain_groq import ChatGroq
        self.model = ChatGroq(
            model=self.settings.intent_model,
            api_key=self.settings.groq_api_key,
            max_tokens=1024,
        )
        self._structured = self.model.with_structured_output(IntentResult)

    def __call__(self, state: AgentState) -> dict:
        logger.info("intent_detection.start", session_id=state.get("session_id"))

        messages = state.get("messages", [])
        if not messages:
            return {"intent": {}, "errors": state.get("errors", []) + ["intent_detection: no messages"]}

        latest = messages[-1].content

        # Include recent conversation turns for follow-up detection (up to 4 prior messages)
        history_lines: list[str] = []
        for msg in messages[-5:-1]:
            role = "User" if msg.type == "human" else "Assistant"
            history_lines.append(f"{role}: {msg.content[:300]}")
        history_block = "\n".join(history_lines) or "None — this is the first message."

        try:
            result: IntentResult = self._structured.invoke([
                SystemMessage(content=_INTENT_SYSTEM),
                HumanMessage(content=(
                    f"Recent conversation:\n{history_block}\n\n"
                    f"Current citizen profile: {state.get('citizen_profile', {})}\n\n"
                    f"Latest user message:\n{latest}"
                )),
            ])

            intent_dict = result.model_dump()
            logger.info(
                "intent_detection.complete",
                intent=intent_dict["primary_intent"],
                confidence=intent_dict["confidence"],
                language=intent_dict["language"],
                life_event=intent_dict.get("life_event"),
            )

            return {
                "intent": intent_dict,
                "language": intent_dict.get("language", "en"),
            }

        except Exception as exc:
            logger.error("intent_detection.error", error=str(exc))
            fallback = {
                "primary_intent": "general_guidance",
                "confidence": 0.0,
                "sub_intents": [],
                "entities": {},
                "requires_more_info": False,
                "missing_info": [],
                "life_event": None,
                "language": state.get("language", "en"),
                "summary": "Could not classify intent",
            }
            return {
                "intent": fallback,
                "errors": state.get("errors", []) + [f"intent_detection: {exc}"],
            }
