"""LLM layer: provider-independent client, structured outputs, record/replay."""
from ..config import LLMSettings
from .base import (LLMBudgetExceeded, LLMCancelled, LLMClient, LLMError, LLMOutputInvalid, LLMRequest, LLMResult,
                   LLMUnavailable)
from .fake import FakeLLM
from .ollama import OllamaClient
from .replay import ReplayLLM
from .structured import Usage, call_structured, parse_json


def build_llm(settings: LLMSettings | None = None) -> LLMClient:
    """Provider from LLM_PROVIDER: ollama (default), replay (Ollama + cassettes) or fake."""
    s = settings or LLMSettings()
    if s.provider == "fake":
        return FakeLLM()
    if s.provider == "replay":
        inner = None if s.replay_mode == "replay" else OllamaClient(s)
        return ReplayLLM(inner, s.cassette_dir, mode=s.replay_mode, model=s.model,
                         temperature=s.temperature, max_tokens=s.max_tokens)
    if s.provider == "ollama":
        return OllamaClient(s)
    raise ValueError(f"LLM_PROVIDER inconnu : {s.provider} (attendu : ollama, replay, fake)")


__all__ = ["LLMClient", "LLMError", "LLMOutputInvalid", "LLMRequest", "LLMResult", "LLMUnavailable",
           "LLMBudgetExceeded", "LLMCancelled", "FakeLLM", "OllamaClient", "ReplayLLM", "Usage", "call_structured",
           "parse_json", "build_llm"]
