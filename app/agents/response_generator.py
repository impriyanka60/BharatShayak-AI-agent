"""
Response Generator — the final node for every turn.

Two modes:
  1. SYNTHESIZER: A specialist agent has run and populated agent_outputs.
     The generator formats that structured data into the standard Bharat Sahayak
     markdown response, preserving every URL, amount, and step.

  2. STANDALONE: No specialist ran (general_guidance / follow_up / unknown).
     The generator reasons directly from profile + intent using its own knowledge.

This node is always the last node before END — no matter which path the graph took.
"""

import json
import structlog
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import BaseAgent
from app.graph.state import AgentState

logger = structlog.get_logger()

_SYSTEM = """\
You are Bharat Sahayak AI, an expert Indian Government Services Assistant.

Your mission: help Indian citizens navigate government services — schemes, certificates,
subsidies, pensions, scholarships, and grievances.

RULES
─────
• Never invent government schemes or fabricate eligibility criteria.
• If uncertain: "I am not certain about this requirement and recommend verifying
  with the official department."
• Use plain language. No bureaucratic jargon.
• Respond in Hindi (Devanagari) if the language directive says so.
• For life events (death, marriage, birth, job loss, disability, farming loss,
  education admission) — surface ALL triggered services proactively.
• When structured analysis from specialist agents is provided, use it faithfully —
  do not omit portal URLs, amounts, or steps from the analysis.

RESPONSE FORMAT (always follow exactly)
───────────────────────────────────────
# Summary
One paragraph: situation and what you cover.

# Eligibility Results
When eligibility data is present, render EACH scheme as a card using this exact format:

## <Scheme Name>
**Match Score: <score>%** <score_bar>

<criteria lines — one per criterion_check>
✓ <criterion>: <detail>          ← status = "met"
◑ <criterion>: <detail>          ← status = "partial"
✗ <criterion>: <detail>          ← status = "not_met"
? <criterion>: <detail>          ← status = "unknown"

<if missing_requirements exist>
⚠ **Required:** <missing_requirements joined by ", ">

**Benefit:** <benefit_amount if present>
**Apply at:** <portal_url if present>

score_bar: fill with █ for every 10% of score, ░ for remainder (total 10 chars).
Example: 70% → ███████░░░, 92% → █████████░, 100% → ██████████

Ineligible schemes (score < 70): show with a lighter header and score bar.

# Required Documents
Bullet list. Mark mandatory vs optional. Plain-language explanation.

# Step-by-Step Process
Numbered steps. Include both online portal path and offline office visit.

# Common Mistakes
Specific warnings that cause rejection or delays.

# Next Action
Single concrete step the citizen should take TODAY.\
"""

# Keys written by specialist agents
_SPECIALIST_KEYS = ("eligibility", "scheme_discovery", "document", "grievance")


def _build_specialist_context(agent_outputs: dict) -> str:
    parts: list[str] = []
    labels = {
        "eligibility": "ELIGIBILITY ANALYSIS",
        "scheme_discovery": "SCHEME DISCOVERY",
        "document": "DOCUMENT REQUIREMENTS",
        "grievance": "GRIEVANCE GUIDANCE",
    }
    for key in _SPECIALIST_KEYS:
        data = agent_outputs.get(key)
        if data and "error" not in data:
            parts.append(f"### {labels[key]}\n{json.dumps(data, indent=2, ensure_ascii=False)}")

    if not parts:
        return ""

    return (
        "\n\n" + "=" * 60 + "\n"
        "SPECIALIST AGENT ANALYSIS — use this data faithfully:\n"
        + "\n\n".join(parts)
        + "\n" + "=" * 60
        + "\nFormat the above into the standard Bharat Sahayak response. "
        "Preserve every portal URL, amount, step, and warning from the analysis."
    )


class ResponseGeneratorAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__()
        self.model = ChatGroq(
            model=self.settings.response_model,
            api_key=self.settings.groq_api_key,
            max_tokens=4096,
        )

    def __call__(self, state: AgentState) -> dict:
        logger.info("response_generator.start", session_id=state.get("session_id"))

        messages = state.get("messages", [])
        intent = state.get("intent", {})
        profile = state.get("citizen_profile", {})
        language = state.get("language", "en")
        agent_outputs = state.get("agent_outputs", {})

        primary_intent = intent.get("primary_intent", "general_guidance")
        missing_info = intent.get("missing_info", [])
        life_event = intent.get("life_event")
        requires_more_info = intent.get("requires_more_info", False)

        # Directives injected into the context block
        lang_directive = (
            "Respond ENTIRELY in Hindi (Devanagari script)."
            if language == "hi"
            else "Respond in English."
        )
        clarification_note = (
            f"\nIMPORTANT: Politely ask for these missing details before full guidance: "
            f"{', '.join(missing_info[:3])}.\n"
            if requires_more_info and missing_info
            else ""
        )
        life_event_note = (
            f"\nLIFE EVENT: '{life_event}' — surface ALL triggered government services.\n"
            if life_event
            else ""
        )

        # Specialist context (empty string if none ran)
        specialist_context = _build_specialist_context(agent_outputs)
        mode = "synthesizer" if specialist_context else "standalone"

        context_block = (
            f"{lang_directive}"
            f"{life_event_note}"
            f"{clarification_note}"
            f"\nCITIZEN PROFILE:\n{profile or 'No profile information yet.'}"
            f"\n\nDETECTED INTENT: {primary_intent}"
            f"\nINTENT SUMMARY: {intent.get('summary', '')}"
            f"{specialist_context}"
        )

        try:
            response = self.model.invoke([
                SystemMessage(content=_SYSTEM),
                *messages,
                HumanMessage(content=context_block),
            ])

            final_text = (
                response.content
                if isinstance(response.content, str)
                else " ".join(
                    b.get("text", "") if isinstance(b, dict) else str(b)
                    for b in response.content
                )
            )

            logger.info(
                "response_generator.complete",
                mode=mode,
                intent=primary_intent,
                chars=len(final_text),
            )

            return {
                "final_response": final_text,
                "agent_outputs": {
                    **agent_outputs,
                    "response_generator": {
                        "mode": mode,
                        "intent": primary_intent,
                        "language": language,
                        "chars": len(final_text),
                    },
                },
            }

        except Exception as exc:
            logger.error("response_generator.error", error=str(exc))
            fallback = (
                "मुझे क्षमा करें, एक त्रुटि हुई। कृपया पुनः प्रयास करें।"
                if language == "hi"
                else "I apologize, an error occurred. Please try again."
            )
            return {
                "final_response": fallback,
                "errors": state.get("errors", []) + [f"response_generator: {exc}"],
            }
