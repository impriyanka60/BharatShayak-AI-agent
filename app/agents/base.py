from abc import ABC, abstractmethod
from typing import Optional

from langchain_groq import ChatGroq

from app.config.settings import get_settings
from app.graph.state import AgentState


class BaseAgent(ABC):
    """
    Minimal base class for all Bharat Sahayak agents.

    Each subclass is a callable node in the LangGraph graph. Nodes receive
    AgentState and return a dict containing only the keys they modify —
    LangGraph merges this partial update back into the state.
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        settings = get_settings()
        self.settings = settings
        self.model = ChatGroq(
            model=model_name or settings.orchestrator_model,
            api_key=settings.groq_api_key,
            max_tokens=4096,
        )

    @abstractmethod
    def __call__(self, state: AgentState) -> dict:
        """Process state and return a partial state update."""

    @property
    def name(self) -> str:
        return self.__class__.__name__
