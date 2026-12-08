"""Admin declarations (GET /admin/catalog) merged into E3's copy of the shared contracts.

Same pattern as E4's admin_catalog: custom.* node types join NODE_TYPE_BY_ID and custom models join MODEL_BY_ID,
so the workflow builder accepts them. Built-in entries are never replaced. Fetched at most every CACHE_S seconds;
when the admin service is down the last known catalog is kept.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Optional

from .clients import ServiceClients, ServiceError
from .contracts import contracts

logger = logging.getLogger(__name__)

CACHE_S = 5.0
_lock = threading.RLock()
_state: Dict[str, Any] = {"at": 0.0, "data": None, "nodes": set(), "models": set()}


def _apply(data: Dict[str, Any]) -> None:
    for t in _state["nodes"]:
        contracts.NODE_TYPE_BY_ID.pop(t, None)
    for m in _state["models"]:
        contracts.MODEL_BY_ID.pop(m, None)
    contracts.MODELS[:] = [m for m in contracts.MODELS if m["id"] not in _state["models"]]
    nodes, models = set(), set()
    for c in data.get("components") or []:
        t = str(c.get("type", ""))
        if t.startswith("custom.") and t not in contracts.NODE_TYPE_BY_ID:
            contracts.NODE_TYPE_BY_ID[t] = c
            nodes.add(t)
    for m in data.get("models") or []:
        if m.get("id") and m["id"] not in contracts.MODEL_BY_ID:
            contracts.MODEL_BY_ID[m["id"]] = m
            contracts.MODELS.append(m)
            models.add(m["id"])
    _state["nodes"], _state["models"] = nodes, models


def sync(clients: ServiceClients, force: bool = False) -> Dict[str, Any]:
    """The current admin catalog (cached); {} when the admin service was never reachable."""
    with _lock:
        if force or time.monotonic() - _state["at"] >= CACHE_S or _state["data"] is None:
            try:
                data = clients.admin_catalog() or {}
            except ServiceError as e:
                logger.warning(f"Admin catalog unavailable, keeping the last known one: {e}")
                data = _state["data"]
            _state["at"] = time.monotonic()
            if data is not None and data != _state["data"]:
                _state["data"] = data
                _apply(data)
        return _state["data"] or {}


def reset() -> None:
    """Tests: forget the cache and remove merged entries."""
    with _lock:
        _apply({})
        _state.update(at=0.0, data=None)


def is_custom_model(model_id: str) -> bool:
    return model_id in _state["models"]


def find(kind: str, id_: str) -> Optional[Dict[str, Any]]:
    key = {"llm-providers": "llm_providers"}.get(kind, kind)
    for d in (_state["data"] or {}).get(key) or []:
        if d.get("id") == id_ or d.get("type") == id_ or d.get("type") == f"custom.{id_}":
            return d
    return None
