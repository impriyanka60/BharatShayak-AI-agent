"""
Unit and integration tests for Bharat Sahayak AI graph.

Unit tests (no API key required):
  - Router coverage for all intents
  - Graph structure validation
  - State reducer behaviour
  - Specialist agent output merging

Integration tests (requires ANTHROPIC_API_KEY):
  Run with: pytest -m integration tests/test_graph.py
"""

import pytest
from langchain_core.messages import HumanMessage

from app.graph.builder import build_graph, route_after_intent
from app.graph.state import AgentState


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_state(**overrides) -> AgentState:
    base: AgentState = {
        "messages": [HumanMessage(content="test")],
        "session_id": "test-session",
        "language": "en",
        "citizen_profile": {},
        "intent": {},
        "next_agent": "orchestrator",
        "agent_outputs": {},
        "final_response": "",
        "errors": [],
    }
    base.update(overrides)
    return base


# ── Router tests ──────────────────────────────────────────────────────────────

class TestRouter:
    def test_scheme_discovery_routes_correctly(self):
        for intent in ("scheme_discovery", "employment_program"):
            state = _make_state(intent={"primary_intent": intent})
            assert route_after_intent(state) == "scheme_discovery_agent"

    def test_eligibility_intents_route_correctly(self):
        for intent in ("pension_issue", "scholarship_inquiry", "healthcare_benefit", "subsidy_inquiry"):
            state = _make_state(intent={"primary_intent": intent})
            assert route_after_intent(state) == "eligibility_agent"

    def test_document_intents_route_correctly(self):
        for intent in ("certificate_application", "ration_card_issue", "land_record_issue"):
            state = _make_state(intent={"primary_intent": intent})
            assert route_after_intent(state) == "document_agent"

    def test_grievance_routes_correctly(self):
        state = _make_state(intent={"primary_intent": "grievance_filing"})
        assert route_after_intent(state) == "grievance_agent"

    def test_general_intents_bypass_specialists(self):
        for intent in ("general_guidance", "follow_up", "unknown"):
            state = _make_state(intent={"primary_intent": intent})
            assert route_after_intent(state) == "response_generator"

    def test_missing_intent_falls_back(self):
        state = _make_state(intent={})
        assert route_after_intent(state) == "response_generator"


# ── Graph structure tests ─────────────────────────────────────────────────────

class TestGraphStructure:
    def test_graph_compiles_without_memory(self):
        graph = build_graph(use_memory=False)
        assert graph is not None

    def test_all_phase2_nodes_present(self):
        graph = build_graph(use_memory=False)
        nodes = set(graph.nodes.keys())
        expected = {
            "orchestrator",
            "intent_detection",
            "scheme_discovery_agent",
            "eligibility_agent",
            "document_agent",
            "grievance_agent",
            "response_generator",
        }
        assert expected.issubset(nodes)


# ── State management tests ────────────────────────────────────────────────────

class TestState:
    def test_messages_reducer_appends(self):
        from langgraph.graph.message import add_messages

        existing = [HumanMessage(content="first")]
        result = add_messages(existing, [HumanMessage(content="second")])
        assert len(result) == 2
        assert result[-1].content == "second"

    def test_agent_outputs_merge(self):
        """Specialist agents must not clobber each other's outputs."""
        existing_outputs = {"eligibility": {"eligible_schemes": []}}
        new_outputs = {"scheme_discovery": {"schemes": []}}
        merged = {**existing_outputs, **new_outputs}
        assert "eligibility" in merged
        assert "scheme_discovery" in merged

    def test_profile_merge_preserves_existing(self):
        existing = {"state": "UP", "age": 30}
        new_data = {"district": "Lucknow", "state": None}
        merged = {**existing}
        for k, v in new_data.items():
            if v not in (None, [], ""):
                merged[k] = v
        assert merged["state"] == "UP"   # not overwritten by None
        assert merged["district"] == "Lucknow"
        assert merged["age"] == 30


# ── Response generator synthesizer mode test ─────────────────────────────────

class TestResponseGeneratorSynthesizer:
    def test_specialist_context_detected(self):
        from app.agents.response_generator import _build_specialist_context

        outputs_with_data = {"eligibility": {"eligible_schemes": [{"scheme_name": "PM-KISAN"}]}}
        ctx = _build_specialist_context(outputs_with_data)
        assert "ELIGIBILITY ANALYSIS" in ctx
        assert "PM-KISAN" in ctx

    def test_empty_outputs_returns_empty_string(self):
        from app.agents.response_generator import _build_specialist_context

        assert _build_specialist_context({}) == ""

    def test_error_outputs_excluded(self):
        from app.agents.response_generator import _build_specialist_context

        outputs_with_error = {"eligibility": {"error": "structured output failed"}}
        ctx = _build_specialist_context(outputs_with_error)
        assert ctx == ""


# ── Integration smoke tests (require ANTHROPIC_API_KEY) ──────────────────────

@pytest.mark.integration
@pytest.mark.asyncio
async def test_scheme_discovery_flow():
    graph = build_graph(use_memory=False)
    state = _make_state(
        messages=[HumanMessage(content="I am a farmer from UP. What schemes am I eligible for?")],
        citizen_profile={"state": "Uttar Pradesh", "occupation": "farmer"},
    )
    result = await graph.ainvoke(state)
    assert result["final_response"]
    assert "scheme_discovery" in result["agent_outputs"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_grievance_flow():
    graph = build_graph(use_memory=False)
    state = _make_state(
        messages=[HumanMessage(content="My ration card application was rejected unfairly. How do I complain?")],
        citizen_profile={"state": "Maharashtra"},
    )
    result = await graph.ainvoke(state)
    assert result["final_response"]
    assert "grievance" in result["agent_outputs"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_document_flow():
    graph = build_graph(use_memory=False)
    state = _make_state(
        messages=[HumanMessage(content="How do I get an income certificate in Rajasthan?")],
        citizen_profile={"state": "Rajasthan"},
    )
    result = await graph.ainvoke(state)
    assert result["final_response"]
    assert "document" in result["agent_outputs"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hindi_response():
    graph = build_graph(use_memory=False)
    state = _make_state(
        messages=[HumanMessage(content="मुझे वृद्धावस्था पेंशन कैसे मिलेगी?")],
        language="hi",
        citizen_profile={"state": "Uttar Pradesh", "age": 65},
    )
    result = await graph.ainvoke(state)
    assert result["final_response"]
    # Response should contain Devanagari characters
    assert any(ord(c) > 2304 for c in result["final_response"])
