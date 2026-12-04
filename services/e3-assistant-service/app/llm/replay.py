"""Record/replay wrapper: identical requests return identical recorded responses (spec: "rejeu identique").

Key = SHA-256 of the canonical request (model, messages, schema, temperature, max_tokens). One JSON
file per request in `cassette_dir`. Modes:
  record  — always call the inner provider and (over)write the cassette;
  replay  — only read cassettes; a missing cassette is an error (never touches the network);
  auto    — replay when the cassette exists, otherwise record.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

from .base import LLMClient, LLMRequest, LLMResult, LLMUnavailable


def request_key(model: str, req: LLMRequest, temperature: float, max_tokens: int) -> str:
    canon = json.dumps({"model": model, "messages": req.messages, "schema": req.json_schema,
                        "temperature": temperature, "max_tokens": max_tokens},
                       sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


class ReplayLLM(LLMClient):
    provider = "replay"

    def __init__(self, inner: LLMClient | None, cassette_dir: Path, mode: str = "auto",
                 model: str | None = None, temperature: float = 0.0, max_tokens: int = 1024):
        if mode not in ("record", "replay", "auto"):
            raise ValueError(f"mode inconnu : {mode}")
        if inner is None and mode != "replay":
            raise ValueError("Un fournisseur réel est requis pour enregistrer.")
        self.inner, self.mode = inner, mode
        self.model = model or (inner.model if inner else "replay")
        self.dir = Path(cassette_dir)
        self.temperature, self.max_tokens = temperature, max_tokens
        self.hits = self.misses = 0

    def _path(self, req: LLMRequest) -> Path:
        t = self.temperature if req.temperature is None else req.temperature
        return self.dir / f"{request_key(self.model, req, t, req.max_tokens or self.max_tokens)}.json"

    def complete(self, req: LLMRequest) -> LLMResult:
        path = self._path(req)
        if self.mode != "record" and path.is_file():
            self.hits += 1
            d: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            return LLMResult(**{**d["result"], "replayed": True})
        if self.mode == "replay":
            raise LLMUnavailable(f"Cassette absente en mode replay : {path.name} (purpose={req.purpose}).")
        self.misses += 1
        res = self.inner.complete(req)  # type: ignore[union-attr]
        self.dir.mkdir(parents=True, exist_ok=True)
        result = {k: v for k, v in res.__dict__.items() if k != "replayed"}
        path.write_text(json.dumps({"purpose": req.purpose, "messages": req.messages, "result": result},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
        return res

    def health(self):
        if self.mode == "replay":
            return {"status": "ready", "provider": "replay", "model": self.model, "cassettes": str(self.dir)}
        return {**(self.inner.health() if self.inner else {}), "provider": f"replay+{getattr(self.inner, 'provider', '?')}"}
