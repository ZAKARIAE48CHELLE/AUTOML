"""Scripted provider for deterministic tests: returns queued responses in order."""
from __future__ import annotations

import json
from typing import Any, Callable, List, Union

from .base import LLMClient, LLMRequest, LLMResult, LLMUnavailable

Script = Union[str, dict, Callable[[LLMRequest], Union[str, dict]]]


class FakeLLM(LLMClient):
    provider = "fake"

    def __init__(self, script: List[Script] | None = None, model: str = "fake-model", available: bool = True):
        self.model = model
        self.script: List[Script] = list(script or [])
        self.available = available
        self.requests: List[LLMRequest] = []

    def push(self, *items: Script) -> "FakeLLM":
        self.script.extend(items)
        return self

    def complete(self, req: LLMRequest) -> LLMResult:
        if not self.available:
            raise LLMUnavailable("Fournisseur LLM factice configuré comme indisponible.")
        self.requests.append(req)
        if not self.script:
            raise AssertionError(f"FakeLLM: no scripted response left for purpose={req.purpose!r}")
        item: Any = self.script.pop(0)
        if callable(item):
            item = item(req)
        text = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        prompt = sum(len(m["content"]) for m in req.messages) // 4
        return LLMResult(text=text, model=self.model, provider=self.provider,
                         prompt_tokens=prompt, completion_tokens=len(text) // 4, latency_ms=0.0)

    def health(self):
        return {"status": "ready" if self.available else "unavailable", "provider": self.provider, "model": self.model}
