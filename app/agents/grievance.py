"""
Grievance Agent — guides citizens through filing and escalating complaints.

Handles intent: grievance_filing.

Covers: CPGRAMS, PM Grievance, state portals, sector-specific portals, RTI.
"""

import structlog
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import BaseAgent
from app.graph.state import AgentState
from app.models.agents import GrievanceOutput

logger = structlog.get_logger()

_SYSTEM = """\
You are an expert on Indian government grievance redressal systems and RTI.

CENTRAL PORTALS (always consider these first):
  CPGRAMS              – pgportal.gov.in        – general central govt grievances
  PM Grievance         – pmindia.gov.in/grievance – PM Office complaints
  MyGov                – mygov.in               – citizen feedback

SECTORAL PORTALS:
  Railways             – railmadad.indianrailways.gov.in
  EPFO                 – epfigms.gov.in
  Income Tax           – e-filing.incometax.gov.in (Grievance tab)
  Banking Ombudsman    – cms.rbi.org.in
  Insurance Ombudsman  – ecoi.co.in
  TRAI (Telecom)       – pgportal.gov.in/trai
  Consumer (NCDRC)     – consumerhelpline.gov.in  (National Consumer Helpline: 1915)
  SEBI (Securities)    – scores.sebi.gov.in
  Aadhaar/UIDAI        – uidai.gov.in (Grievance section)

STATE PORTALS (examples — adapt to citizen's state):
  Uttar Pradesh        – jansunwai.up.nic.in  / CM Helpline: 1076
  Maharashtra          – grievances.maharashtra.gov.in
  Rajasthan            – sampark.rajasthan.gov.in  / CM Helpline: 181
  Madhya Pradesh       – samadhan.mp.gov.in
  Tamil Nadu           – cms.tn.gov.in
  Karnataka            – egram.karnataka.gov.in
  Others               – check <state>.gov.in for CM Helpline or e-district grievance

RTI ACT 2005:
  Central RTI          – rtionline.gov.in  (fee: ₹10; free for BPL)
  Response deadline    – 30 days (48 hours for life/liberty matters)
  First Appeal         – to the First Appellate Authority in same department (30 days to respond)
  Second Appeal / Complaint – Central Information Commission (CIC) — cic.gov.in

ESCALATION LADDER (general):
  1. File at lowest competent level (district/block office)
  2. CPGRAMS or state portal
  3. Senior officer / department secretary
  4. RTI if information is being withheld
  5. High Court / Supreme Court if fundamental rights violated

Rules:
• Recommend the MOST targeted portal first (sector-specific beats general).
• Give realistic resolution timelines.
• Include RTI guidance whenever it strengthens the citizen's case.
• Only mention portals and laws that actually exist.
• For BPL citizens, note RTI fee waiver.\
"""


class GrievanceAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__()
        model = ChatGroq(
            model=self.settings.response_model,
            api_key=self.settings.groq_api_key,
            max_tokens=3000,
        )
        self._structured = model.with_structured_output(GrievanceOutput)

    def __call__(self, state: AgentState) -> dict:
        logger.info("grievance_agent.start", session_id=state.get("session_id"))

        profile = state.get("citizen_profile", {})
        intent = state.get("intent", {})
        messages = state.get("messages", [])
        latest_query = messages[-1].content if messages else ""

        entities = intent.get("entities") or {}
        department = entities.get("department") if isinstance(entities, dict) else None

        try:
            result: GrievanceOutput = self._structured.invoke([
                SystemMessage(content=_SYSTEM),
                HumanMessage(content=(
                    f"CITIZEN'S COMPLAINT:\n{latest_query}\n\n"
                    f"STATE: {profile.get('state', 'Not specified')}\n"
                    f"CATEGORY: {profile.get('category', 'Not specified')}\n"
                    f"IS BPL: {profile.get('is_bpl', 'Not specified')}\n"
                    + (f"DEPARTMENT/MINISTRY: {department}\n" if department else "")
                    + "\nIdentify the best grievance filing path. "
                    "Include RTI guidance if it would strengthen this case."
                )),
            ])

            logger.info(
                "grievance_agent.complete",
                portals=len(result.recommended_portals),
                rti=result.rti_applicable,
            )

            return {
                "agent_outputs": {
                    **state.get("agent_outputs", {}),
                    "grievance": result.model_dump(),
                }
            }

        except Exception as exc:
            logger.error("grievance_agent.error", error=str(exc))
            return {
                "agent_outputs": {
                    **state.get("agent_outputs", {}),
                    "grievance": {"error": str(exc)},
                },
                "errors": state.get("errors", []) + [f"grievance_agent: {exc}"],
            }
