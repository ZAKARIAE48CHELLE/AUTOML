"""Declarations from the admin service, merged into E2's model catalog.

Fetched at most every CACHE_S seconds from ADMIN_SERVICE_URL/admin/catalog.
Built-in models in packages/contracts/models.json are never overwritten.
"""
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import httpx

try:
    from .contracts import contracts
except (ImportError, ValueError):
    from contracts import contracts

logger = logging.getLogger(__name__)

ADMIN_URL = os.getenv("ADMIN_SERVICE_URL", "")
CACHE_S = 5.0
_client: Optional[Any] = None  # tests swap in a TestClient of services/admin-service
lock = threading.RLock()
_state: Dict[str, Any] = {"at": 0.0, "models": {}, "metrics": {}}


def _fetch() -> Optional[Dict[str, Any]]:
    url = os.getenv("ADMIN_SERVICE_URL", ADMIN_URL)
    if not url and _client is None:
        return None
    try:
        r = (_client or httpx).get(f"{'' if _client else url}/admin/catalog", timeout=2.0)
        r.raise_for_status()
        return r.json()
    except (httpx.HTTPError, ValueError) as e:
        logger.warning("Admin catalog unavailable, keeping cached models: %s", e)
        return None


def _apply_metrics(metrics: List[Dict[str, Any]]) -> None:
    for mid, tasks in _state["metrics"].items():
        contracts.METRICS.pop(mid, None)
        contracts.MINIMIZE_METRICS.discard(mid)
        for t in tasks:
            lst = contracts.PIPELINE_TYPES[t]["metrics"]
            if mid in lst:
                lst.remove(mid)
    added: Dict[str, List[str]] = {}
    for m in metrics:
        mid = m.get("id")
        if not mid or mid in contracts.METRICS:
            continue
        contracts.METRICS[mid] = {"id": mid, "label": m.get("label", mid), "direction": m.get("direction", "maximize")}
        if m.get("direction") == "minimize":
            contracts.MINIMIZE_METRICS.add(mid)
        added[mid] = [t for t in m.get("task", []) if t in contracts.PIPELINE_TYPES]
        for t in added[mid]:
            contracts.PIPELINE_TYPES[t]["metrics"].append(mid)
    _state["metrics"] = added


def _sync() -> Dict[str, Dict[str, Any]]:
    now = time.monotonic()
    with lock:
        if now - _state["at"] < CACHE_S:
            return _state["models"]
        data = _fetch()
        _state["at"] = now
        if data is not None:
            _state["models"] = {
                m["id"]: m
                for m in (data.get("models") or [])
                if m.get("id") and m["id"] not in contracts.MODEL_BY_ID
            }
            _apply_metrics(data.get("metrics") or [])
        return _state["models"]


def custom_metrics() -> List[str]:
    """Returns currently synced Admin-declared custom metric IDs."""
    with lock:
        _sync()
        return list(_state["metrics"].keys())


def all_models() -> List[Dict[str, Any]]:
    """Returns built-in models followed by Admin-declared custom models."""
    with lock:
        custom = _sync()
        return list(contracts.MODELS) + list(custom.values())


def model_by_id(model_id: str) -> Optional[Dict[str, Any]]:
    """Resolves a model spec from built-in contracts first, then Admin-declared models."""
    built_in = contracts.MODEL_BY_ID.get(model_id)
    if built_in is not None:
        return built_in
    with lock:
        return _sync().get(model_id)


def is_custom_model(model_id: str) -> bool:
    """Returns True if model_id is a non-built-in model declared in admin-service."""
    if model_id in contracts.MODEL_BY_ID:
        return False
    with lock:
        return model_id in _sync()
