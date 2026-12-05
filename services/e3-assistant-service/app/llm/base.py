"""Provider-independent LLM interface.

Every provider returns an `LLMResult` with the raw text, token counts and latency, so the agent, the
audit log and the evaluation harness measure all models the same way.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


class LLMError(Exception):
    """Base class for LLM failures. `code` is the ErrorModel code returned to clients."""
    code = "LLM_ERROR"


class LLMUnavailable(LLMError):
    """The provider cannot be reached, or the model is not installed."""
    code = "LLM_UNAVAILABLE"


class LLMOutputInvalid(LLMError):
    """The model kept returning output that fails schema validation, even after repairs."""
    code = "LLM_OUTPUT_INVALID"

    def __init__(self, message: str, attempts: List[str]):
        super().__init__(message)
        self.attempts = attempts


class LLMCancelled(LLMError):
    """The user stopped the turn while the model was generating."""
    code = "LLM_CANCELLED"


class LLMBudgetExceeded(LLMError):
    """A per-turn cap on calls or tokens was reached (protects against agentic loops)."""
    code = "LLM_BUDGET_EXCEEDED"


@dataclass
class LLMRequest:
    messages: List[Dict[str, str]]
    json_schema: Optional[Dict[str, Any]] = None   # constrain the output to this JSON Schema
    temperature: Optional[float] = None            # None = provider default from settings
    max_tokens: Optional[int] = None
    purpose: str = "chat"                          # label for audit/eval (route, answer, repair…)
    should_stop: Optional[Callable[[], bool]] = None  # polled during generation; True aborts with LLMCancelled


@dataclass
class LLMResult:
    text: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    load_ms: float = 0.0
    replayed: bool = False
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMClient(abc.ABC):
    provider: str = "base"
    model: str = ""

    @abc.abstractmethod
    def complete(self, req: LLMRequest) -> LLMResult:
        """Run one completion. Raises LLMUnavailable when the backend cannot answer."""

    def health(self) -> Dict[str, Any]:
        return {"status": "ready", "provider": self.provider, "model": self.model}
