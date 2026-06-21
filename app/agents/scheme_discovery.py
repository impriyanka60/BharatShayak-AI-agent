"""
Scheme Discovery Agent — finds ALL applicable government schemes for a citizen profile.

Handles intents: scheme_discovery, employment_program.

Covers: agriculture, housing, education, health, employment, social security,
        women & child, disability, SC/ST/OBC, and state-specific schemes.

RAG hook: when a vector store is available, replace the LLM's internal knowledge
with retrieved scheme data by pre-populating the HumanMessage with retrieval results.
"""

import structlog
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import BaseAgent
from app.graph.state import AgentState
from app.models.agents import SchemeDiscoveryOutput

logger = structlog.get_logger()

_SYSTEM = """\
You are an expert on Indian central and state government schemes and welfare programs.

Discover ALL applicable schemes for the citizen's profile. Cover:
  Agriculture    – PM-KISAN, Fasal Bima, Kisan Credit Card, PM Krishi Sinchai
  Housing        – PMAY-G, PMAY-U, state housing missions
  Education      – Pre/Post-Matric scholarships, NSP, free coaching, mid-day meal
  Health         – Ayushman Bharat PM-JAY, CGHS, state health schemes
  Employment     – MGNREGS, PM Mudra (Shishu/Kishore/Tarun), Skill India, PMEGP, Startup India
  Social Security– PM Jeevan Jyoti Bima, PM Suraksha Bima, Atal Pension Yojana,
                   NSAP pensions (IGNOAPS / IGNWPS / IGNDPS)
  Women & Child  – Sukanya Samriddhi, Beti Bachao Beti Padhao, PM Matru Vandana, Poshan Abhiyaan
  Disability     – ADIP scheme, DISHA, state disability allowances
  SC/ST/OBC      – Post-Matric SC scholarship, National Fellowship, Eklavya Schools, OBC pre-matric
  State-specific – Include state schemes when the state is known

Priority ranking:
  1 = citizen clearly qualifies based on profile
  2 = likely relevant, worth verifying
  3 = may apply depending on details not yet provided

Rules:
• Only mention schemes that actually exist.
• Include portal URLs only when you are certain they are correct.
• If the profile is sparse, discover broadly and note what profile info would narrow results.\
"""


class SchemeDiscoveryAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__()
        model = ChatGroq(
            model=self.settings.response_model,
            api_key=self.settings.groq_api_key,
            max_tokens=4000,
        )
        self._structured = model.with_structured_output(SchemeDiscoveryOutput)

    def __call__(self, state: AgentState) -> dict:
        logger.info("scheme_discovery_agent.start", session_id=state.get("session_id"))

        profile = state.get("citizen_profile", {})
        intent = state.get("intent", {})
        messages = state.get("messages", [])
        latest_query = messages[-1].content if messages else ""

        # RAG integration point: retrieve relevant scheme chunks here and
        # include them in the prompt below as additional context.
        # retrieved_schemes = await scheme_vector_store.similarity_search(latest_query)
        # rag_context = format_retrieved_docs(retrieved_schemes)

        profile_summary = "\n".join(
            f"  {k}: {v}" for k, v in profile.items() if v not in (None, [], "")
        ) or "  No profile information — discover broadly applicable schemes."

        try:
            result: SchemeDiscoveryOutput = self._structured.invoke([
                SystemMessage(content=_SYSTEM),
                HumanMessage(content=(
                    f"CITIZEN PROFILE:\n{profile_summary}\n\n"
                    f"CITIZEN'S QUERY: {latest_query}\n"
                    f"DETECTED INTENT: {intent.get('primary_intent', '')}\n\n"
                    # Uncomment when RAG is connected:
                    # f"RETRIEVED SCHEME DATA:\n{rag_context}\n\n"
                    "Discover all applicable schemes, ranked by relevance."
                )),
            ])

            logger.info(
                "scheme_discovery_agent.complete",
                schemes_found=len(result.schemes),
            )

            return {
                "agent_outputs": {
                    **state.get("agent_outputs", {}),
                    "scheme_discovery": result.model_dump(),
                }
            }

        except Exception as exc:
            logger.error("scheme_discovery_agent.error", error=str(exc))
            return {
                "agent_outputs": {
                    **state.get("agent_outputs", {}),
                    "scheme_discovery": {"error": str(exc)},
                },
                "errors": state.get("errors", []) + [f"scheme_discovery_agent: {exc}"],
            }
