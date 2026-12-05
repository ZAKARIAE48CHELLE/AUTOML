"""Ollama provider (local inference). Uses /api/chat with `format=<JSON Schema>` for structured outputs."""
from __future__ import annotations

import json
import time
from typing import Any, Dict

import httpx

from ..config import LLMSettings
from .base import LLMCancelled, LLMClient, LLMRequest, LLMResult, LLMUnavailable


class OllamaClient(LLMClient):
    provider = "ollama"

    def __init__(self, settings: LLMSettings, http: httpx.Client | None = None):
        self.s = settings
        self.model = settings.model
        self._http = http or httpx.Client(base_url=settings.base_url, timeout=settings.timeout_s)

    def complete(self, req: LLMRequest) -> LLMResult:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": req.messages,
            "stream": False,
            "think": self.s.think,
            "keep_alive": self.s.keep_alive,
            "options": {
                "temperature": self.s.temperature if req.temperature is None else req.temperature,
                "num_ctx": self.s.num_ctx,
                "num_predict": req.max_tokens or self.s.max_tokens,
                "seed": self.s.seed,
            },
        }
        if req.json_schema is not None:
            body["format"] = req.json_schema
        if req.should_stop is not None:
            return self._stream(body, req.should_stop)
        t0 = time.perf_counter()
        try:
            r = self._http.post("/api/chat", json=body)
        except httpx.HTTPError as e:
            raise LLMUnavailable(f"Ollama injoignable à {self.s.base_url} : {e.__class__.__name__}: {e}") from e
        self._check_status(r)
        return self._result(r.json(), (r.json().get("message") or {}).get("content", ""), (time.perf_counter() - t0) * 1000)

    def _stream(self, body: Dict[str, Any], should_stop) -> LLMResult:
        """Streamed generation, so a stop request can interrupt it: closing the stream makes Ollama stop."""
        t0 = time.perf_counter()
        parts, last = [], {}
        try:
            with self._http.stream("POST", "/api/chat", json={**body, "stream": True}) as r:
                if r.status_code >= 400:
                    r.read()
                    self._check_status(r)
                for line in r.iter_lines():
                    if should_stop():
                        raise LLMCancelled("Réponse arrêtée par l'utilisateur.")
                    if not line:
                        continue
                    d = json.loads(line)
                    if d.get("error"):
                        raise LLMUnavailable(f"Ollama : {str(d['error'])[:300]}")
                    parts.append((d.get("message") or {}).get("content", ""))
                    if d.get("done"):
                        last = d
                        break
        except httpx.HTTPError as e:
            raise LLMUnavailable(f"Ollama injoignable à {self.s.base_url} : {e.__class__.__name__}: {e}") from e
        return self._result(last, "".join(parts), (time.perf_counter() - t0) * 1000)

    def _check_status(self, r: httpx.Response) -> None:
        if r.status_code == 404:
            raise LLMUnavailable(f"Modèle « {self.model} » absent d'Ollama (ollama pull {self.model}).")
        if r.status_code >= 400:
            try:
                msg = r.json().get("error") or r.text
            except ValueError:
                msg = r.text
            raise LLMUnavailable(f"Ollama a répondu {r.status_code} : {str(msg)[:300]}")

    def _result(self, d: Dict[str, Any], text: str, latency: float) -> LLMResult:
        return LLMResult(
            text=text,
            model=d.get("model", self.model),
            provider=self.provider,
            prompt_tokens=int(d.get("prompt_eval_count") or 0),
            completion_tokens=int(d.get("eval_count") or 0),
            latency_ms=round(latency, 1),
            load_ms=round((d.get("load_duration") or 0) / 1e6, 1),
            raw={"done_reason": d.get("done_reason"), "total_duration_ms": round((d.get("total_duration") or 0) / 1e6, 1)},
        )

    def health(self) -> Dict[str, Any]:
        """Checks the server and that the configured model is installed (without loading it)."""
        try:
            r = self._http.get("/api/tags", timeout=3.0)
            r.raise_for_status()
        except httpx.HTTPError as e:
            return {"status": "unavailable", "provider": self.provider, "model": self.model,
                    "error": f"Ollama injoignable à {self.s.base_url} ({e.__class__.__name__})"}
        names = {m.get("name") for m in r.json().get("models", [])} | {m.get("model") for m in r.json().get("models", [])}
        if self.model not in names:
            return {"status": "unavailable", "provider": self.provider, "model": self.model,
                    "error": f"Modèle absent : ollama pull {self.model}"}
        return {"status": "ready", "provider": self.provider, "model": self.model}
