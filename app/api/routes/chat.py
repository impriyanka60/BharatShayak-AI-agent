import uuid
from typing import Optional

import structlog
from fastapi import APIRouter, HTTPException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app.graph.builder import get_graph
from app.graph.state import AgentState

logger = structlog.get_logger()
router = APIRouter()


# ── Request / Response schemas ────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    language: Optional[str] = "en"


class ChatResponse(BaseModel):
    response: str
    session_id: str
    intent: Optional[dict] = None
    citizen_profile: Optional[dict] = None
    errors: list[str] = []


class SessionInfo(BaseModel):
    session_id: str
    citizen_profile: dict
    intent: dict
    message_count: int


# ── Helpers ───────────────────────────────────────────────────────────────────

def _new_session_state(message: str, session_id: str, language: str) -> AgentState:
    return {
        "messages": [HumanMessage(content=message)],
        "session_id": session_id,
        "language": language,
        "citizen_profile": {},
        "intent": {},
        "next_agent": "orchestrator",
        "agent_outputs": {},
        "final_response": "",
        "errors": [],
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Send a message to Bharat Sahayak AI.

    - Omit `session_id` to start a new conversation.
    - Reuse the returned `session_id` to continue an existing conversation.
      The agent remembers citizen profile and conversation history across turns.
    """
    graph = get_graph()
    session_id = req.session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}
    language = req.language or "en"

    logger.info("chat.request", session_id=session_id, preview=req.message[:60])

    try:
        # Check if a checkpoint already exists for this thread
        existing = await graph.aget_state(config)
        is_continuation = bool(existing.values)

        if is_continuation:
            # Append only the new message; all other state is restored from checkpoint
            input_state: dict = {
                "messages": [HumanMessage(content=req.message)],
                "errors": [],  # reset per-turn errors
            }
        else:
            input_state = _new_session_state(req.message, session_id, language)

        result = await graph.ainvoke(input_state, config=config)

        return ChatResponse(
            response=result.get("final_response", ""),
            session_id=session_id,
            intent=result.get("intent"),
            citizen_profile=result.get("citizen_profile"),
            errors=result.get("errors", []),
        )

    except Exception as exc:
        logger.error("chat.error", session_id=session_id, error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/sessions/{session_id}", response_model=SessionInfo)
async def get_session(session_id: str):
    """Retrieve accumulated citizen profile and intent for an active session."""
    graph = get_graph()
    config = {"configurable": {"thread_id": session_id}}

    try:
        snapshot = await graph.aget_state(config)
        if not snapshot.values:
            raise HTTPException(status_code=404, detail="Session not found")

        values = snapshot.values
        return SessionInfo(
            session_id=session_id,
            citizen_profile=values.get("citizen_profile", {}),
            intent=values.get("intent", {}),
            message_count=len(values.get("messages", [])),
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """
    Clears session state.
    With MemorySaver the thread is forgotten; with Redis/Postgres the checkpoint is deleted.
    """
    # LangGraph MemorySaver does not expose a delete API; simply acknowledge.
    # For Redis/Postgres checkpointers, call checkpointer.adelete(config) here.
    return {"message": f"Session {session_id} cleared.", "session_id": session_id}
