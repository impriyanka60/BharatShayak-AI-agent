"""
LangGraph graph builder — Phase 2.

Full flow:
    START
      │
      ▼
  orchestrator            ← extract citizen profile
      │
      ▼
  intent_detection        ← classify intent (structured output)
      │
      ▼ (conditional routing)
  ┌──────────────────────────────────────────────────────┐
  │ scheme_discovery_agent  ← scheme_discovery           │
  │ eligibility_agent       ← pension/scholarship/health │
  │ document_agent          ← certificate/ration/land    │
  │ grievance_agent         ← grievance_filing           │
  │ response_generator      ← general / follow_up        │
  └──────────────────────────────────────────────────────┘
      │ (all specialist nodes flow here)
      ▼
  response_generator      ← synthesizes specialist output → markdown
      │
      ▼
     END

Extension checklist (to add a new agent):
  1. Create app/agents/<name>.py extending BaseAgent.
  2. Add its output model to app/models/agents.py.
  3. Add the intent(s) → "<name>" mapping in _INTENT_ROUTING below.
  4. Uncomment/add: graph.add_node("<name>", YourAgent())
  5. Add: graph.add_edge("<name>", "response_generator")
  6. Add "<name>" to the conditional edges dict.
  Nothing else needs to change.
"""

from langgraph.graph import END, START, StateGraph

from app.agents.document import DocumentAgent
from app.agents.eligibility import EligibilityAgent
from app.agents.grievance import GrievanceAgent
from app.agents.intent_detection import IntentDetectionAgent
from app.agents.orchestrator import OrchestratorAgent
from app.agents.response_generator import ResponseGeneratorAgent
from app.agents.scheme_discovery import SchemeDiscoveryAgent
from app.graph.state import AgentState
from app.memory.checkpointer import get_checkpointer

# ── Intent routing table ──────────────────────────────────────────────────────
# Maps IntentType value → node name.
# Specialist agents enrich agent_outputs; response_generator always synthesizes last.

_INTENT_ROUTING: dict[str, str] = {
    # Scheme / benefit discovery
    "scheme_discovery": "scheme_discovery_agent",
    "employment_program": "scheme_discovery_agent",

    # Eligibility checks
    "pension_issue": "eligibility_agent",
    "scholarship_inquiry": "eligibility_agent",
    "healthcare_benefit": "eligibility_agent",
    "subsidy_inquiry": "eligibility_agent",

    # Document / procedure lookups
    "certificate_application": "document_agent",
    "ration_card_issue": "document_agent",
    "land_record_issue": "document_agent",

    # Grievance filing
    "grievance_filing": "grievance_agent",

    # Catch-all — response_generator handles directly
    "general_guidance": "response_generator",
    "follow_up": "response_generator",
    "unknown": "response_generator",
}


def route_after_intent(state: AgentState) -> str:
    intent = state.get("intent", {})
    primary = intent.get("primary_intent", "unknown")
    return _INTENT_ROUTING.get(primary, "response_generator")


def build_graph(use_memory: bool = True):
    """
    Compile and return the LangGraph StateGraph.

    Args:
        use_memory: Attach a checkpointer for multi-turn session memory.
                    Pass False for stateless / unit-test usage.
    """
    graph = StateGraph(AgentState)

    # ── Nodes ─────────────────────────────────────────────────────────────────
    graph.add_node("orchestrator", OrchestratorAgent())
    graph.add_node("intent_detection", IntentDetectionAgent())

    # Specialist agents (Phase 2)
    graph.add_node("scheme_discovery_agent", SchemeDiscoveryAgent())
    graph.add_node("eligibility_agent", EligibilityAgent())
    graph.add_node("document_agent", DocumentAgent())
    graph.add_node("grievance_agent", GrievanceAgent())

    # Final synthesizer — always last
    graph.add_node("response_generator", ResponseGeneratorAgent())

    # ── Edges ─────────────────────────────────────────────────────────────────
    graph.add_edge(START, "orchestrator")
    graph.add_edge("orchestrator", "intent_detection")

    # Conditional branch after intent detection
    graph.add_conditional_edges(
        "intent_detection",
        route_after_intent,
        {
            "scheme_discovery_agent": "scheme_discovery_agent",
            "eligibility_agent": "eligibility_agent",
            "document_agent": "document_agent",
            "grievance_agent": "grievance_agent",
            "response_generator": "response_generator",
        },
    )

    # All specialist agents converge on the synthesizer
    graph.add_edge("scheme_discovery_agent", "response_generator")
    graph.add_edge("eligibility_agent", "response_generator")
    graph.add_edge("document_agent", "response_generator")
    graph.add_edge("grievance_agent", "response_generator")

    graph.add_edge("response_generator", END)

    checkpointer = get_checkpointer() if use_memory else None
    return graph.compile(checkpointer=checkpointer)


# Module-level singleton
_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph(use_memory=True)
    return _compiled_graph
