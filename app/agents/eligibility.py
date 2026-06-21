"""
Eligibility Agent — checks whether a citizen qualifies for schemes in their category.

Handles intents: pension_issue, scholarship_inquiry, healthcare_benefit,
                 subsidy_inquiry, and any intent where eligibility is the core question.

Output goes into agent_outputs["eligibility"]; Response Generator synthesizes it.
"""

import structlog
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import BaseAgent
from app.graph.state import AgentState
from app.models.agents import CriteriaCheck, EligibilityOutput, SchemeEligibilityItem

logger = structlog.get_logger()

_SYSTEM = """\
You are an expert on Indian government scheme eligibility criteria.

Analyze the citizen's profile against ALL relevant schemes for their stated need.
For EACH scheme, break down eligibility into individual criteria checks.

CRITERIA TYPES to consider (use whichever apply to each scheme):
  Income      – does annual_income fall within the scheme's limit?
  Age         – does age meet the scheme's age band?
  Category    – does caste category (SC/ST/OBC/General/EWS) qualify?
  State       – is the citizen in an eligible state?
  Occupation  – does occupation match (farmer/student/etc.)?
  Gender      – any gender restriction?
  Disability  – disability requirement if applicable
  BPL Status  – Below Poverty Line requirement
  Document    – any mandatory document the citizen has confirmed they hold
  Land        – land ownership criteria (PM-KISAN etc.)

For each criterion:
  status = "met"      → profile clearly satisfies this criterion
  status = "partial"  → borderline, assumed, or conditionally met
  status = "not_met"  → profile clearly fails this criterion
  status = "unknown"  → profile data is missing to judge

  weight = how important this criterion is for THIS scheme (5–40),
           all weights for a scheme should sum to approximately 100.

Rules:
• Only include schemes that actually exist — do not invent programs.
• Be specific: exact income limits (e.g. < ₹2.5L/yr), exact age bands, state names.
• Include portal URLs only when you are certain they are correct.
• Set eligible=true only when the citizen clearly qualifies on the major criteria.\
"""


def _compute_score(checks: list[CriteriaCheck]) -> int:
    """Deterministic scoring — LLM judges criteria, Python does the math."""
    if not checks:
        return 0
    total_weight = sum(c.weight for c in checks)
    if not total_weight:
        return 0
    earned = sum(
        c.weight if c.status == "met"
        else int(c.weight * 0.5) if c.status == "partial"
        else 0
        for c in checks
    )
    return round(earned / total_weight * 100)


def _apply_scores(schemes: list[SchemeEligibilityItem]) -> list[SchemeEligibilityItem]:
    for scheme in schemes:
        scheme.match_score = _compute_score(scheme.criteria_checks)
    return schemes


class EligibilityAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__()
        model = ChatGroq(
            model=self.settings.response_model,
            api_key=self.settings.groq_api_key,
            max_tokens=4000,
        )
        self._structured = model.with_structured_output(EligibilityOutput)

    def __call__(self, state: AgentState) -> dict:
        logger.info("eligibility_agent.start", session_id=state.get("session_id"))

        profile = state.get("citizen_profile", {})
        intent = state.get("intent", {})
        messages = state.get("messages", [])
        latest_query = messages[-1].content if messages else ""

        primary_intent = intent.get("primary_intent", "")
        entities = intent.get("entities") or {}
        scheme_name = entities.get("scheme_name") if isinstance(entities, dict) else None

        try:
            result: EligibilityOutput = self._structured.invoke([
                SystemMessage(content=_SYSTEM),
                HumanMessage(content=(
                    f"CITIZEN PROFILE:\n{profile or 'No profile provided.'}\n\n"
                    f"INTENT: {primary_intent}\n"
                    + (f"SPECIFIC SCHEME: {scheme_name}\n" if scheme_name else "")
                    + f"\nCITIZEN'S QUERY:\n{latest_query}"
                )),
            ])

            # Deterministic scoring — override whatever LLM put in match_score
            result.eligible_schemes = _apply_scores(result.eligible_schemes)
            result.ineligible_schemes = _apply_scores(result.ineligible_schemes)

            # Re-classify based on computed score (>= 70 = eligible)
            all_schemes = result.eligible_schemes + result.ineligible_schemes
            result.eligible_schemes = [s for s in all_schemes if s.match_score >= 70]
            result.ineligible_schemes = [s for s in all_schemes if s.match_score < 70]

            # Sort by score descending
            result.eligible_schemes.sort(key=lambda s: s.match_score, reverse=True)
            result.ineligible_schemes.sort(key=lambda s: s.match_score, reverse=True)

            logger.info(
                "eligibility_agent.complete",
                eligible=len(result.eligible_schemes),
                ineligible=len(result.ineligible_schemes),
                top_score=result.eligible_schemes[0].match_score if result.eligible_schemes else 0,
            )

            return {
                "agent_outputs": {
                    **state.get("agent_outputs", {}),
                    "eligibility": result.model_dump(),
                }
            }

        except Exception as exc:
            logger.error("eligibility_agent.error", error=str(exc))
            return {
                "agent_outputs": {
                    **state.get("agent_outputs", {}),
                    "eligibility": {"error": str(exc)},
                },
                "errors": state.get("errors", []) + [f"eligibility_agent: {exc}"],
            }
