from typing import Annotated, Any
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    """
    Shared state threaded through every LangGraph node.

    Reducers:
      - messages: add_messages appends rather than overwrites, enabling
        multi-turn conversation history across checkpointed sessions.

    All other fields use last-write-wins semantics. Agents return only
    the keys they modify; unmodified keys retain their checkpoint values.
    """

    # Conversation history — append-only via add_messages reducer
    messages: Annotated[list[BaseMessage], add_messages]

    # Session identity
    session_id: str
    language: str  # "en" | "hi"

    # Citizen profile accumulated across turns (dict for TypedDict compat)
    citizen_profile: dict[str, Any]

    # Output from IntentDetectionAgent (serialised IntentResult)
    intent: dict[str, Any]

    # Routing hint written by Orchestrator, read by conditional edge
    next_agent: str

    # Each specialist agent stores its output here for the Synthesizer
    agent_outputs: dict[str, Any]

    # Final markdown response sent to the citizen
    final_response: str

    # Non-fatal errors accumulated during a turn
    errors: list[str]
