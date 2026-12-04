"""Schema-constrained calls with Pydantic validation and at most two repairs (spec §2)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from .base import LLMBudgetExceeded, LLMClient, LLMOutputInvalid, LLMRequest, LLMResult

T = TypeVar("T", bound=BaseModel)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


@dataclass
class Usage:
    """Accumulates cost/latency of every LLM call made during one user turn."""
    calls: List[Dict[str, Any]] = field(default_factory=list)
    max_calls: int = 10
    max_tokens: int = 40000

    @property
    def prompt_tokens(self) -> int:
        return sum(c["prompt_tokens"] for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(c["completion_tokens"] for c in self.calls)

    @property
    def latency_ms(self) -> float:
        return round(sum(c["latency_ms"] for c in self.calls), 1)

    def check(self) -> None:
        if len(self.calls) >= self.max_calls:
            raise LLMBudgetExceeded(f"Plafond d'appels LLM atteint ({self.max_calls} par tour).")
        if self.prompt_tokens + self.completion_tokens >= self.max_tokens:
            raise LLMBudgetExceeded(f"Plafond de jetons atteint ({self.max_tokens} par tour).")

    def add(self, res: LLMResult, purpose: str, ok: bool) -> None:
        self.calls.append({"purpose": purpose, "model": res.model, "provider": res.provider, "ok": ok,
                           "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                           "latency_ms": res.latency_ms, "replayed": res.replayed})

    def summary(self) -> Dict[str, Any]:
        return {"llm_calls": len(self.calls), "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "llm_latency_ms": self.latency_ms,
                "repairs": sum(1 for c in self.calls if c["purpose"].endswith(":repair"))}


def parse_json(text: str) -> Any:
    return json.loads(_FENCE.sub("", text.strip()))


def call_structured(llm: LLMClient, messages: List[Dict[str, str]], model: Type[T], *,
                    usage: Optional[Usage] = None, purpose: str = "structured", max_repairs: int = 2,
                    schema: Optional[Dict[str, Any]] = None, temperature: Optional[float] = None,
                    max_tokens: Optional[int] = None, should_stop=None) -> T:
    """Ask for JSON matching `schema` (default: the Pydantic model's schema) and validate it.

    On invalid JSON or a validation error, the errors are sent back to the model; after `max_repairs`
    failed repairs an LLMOutputInvalid is raised. Nothing invalid is ever returned.
    """
    usage = usage or Usage()
    schema = schema or model.model_json_schema()
    msgs = list(messages)
    attempts: List[str] = []
    for attempt in range(max_repairs + 1):
        usage.check()
        p = purpose if attempt == 0 else f"{purpose}:repair"
        res = llm.complete(LLMRequest(messages=msgs, json_schema=schema, purpose=p, should_stop=should_stop,
                                      temperature=temperature, max_tokens=max_tokens))
        attempts.append(res.text)
        try:
            value = model.model_validate(parse_json(res.text))
            usage.add(res, p, ok=True)
            return value
        except (ValueError, ValidationError) as e:
            usage.add(res, p, ok=False)
            err = e.errors(include_url=False) if isinstance(e, ValidationError) else str(e)
            msgs = msgs + [
                {"role": "assistant", "content": res.text[:2000]},
                {"role": "user", "content": "Ta réponse est invalide. Erreurs de validation : "
                                            f"{json.dumps(err, ensure_ascii=False, default=str)[:1500]}. "
                                            "Renvoie uniquement un JSON corrigé conforme au schéma."},
            ]
    raise LLMOutputInvalid(f"Sortie LLM invalide après {max_repairs} réparations ({purpose}).", attempts)
