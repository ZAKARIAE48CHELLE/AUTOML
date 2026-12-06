"""Declarations from the admin service, merged into E4's catalogs.

custom.* node types (E4 components, code included) join CATALOG; E2 metrics join the shared pipeline metric lists so
V11 accepts them. Built-in entries are never touched. Fetched at most every CACHE_S seconds; when the admin
service is down the last known catalog is kept.
"""
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import httpx

from .contracts import contracts

logger = logging.getLogger(__name__)

ADMIN_URL = os.getenv("ADMIN_SERVICE_URL", "")
CACHE_S = 5.0
_client: Optional[Any] = None  # tests swap in a TestClient of services/admin-service
# Re-entrant: request threads hold it while reading CATALOG (and may sync inside), so sync can't change it mid-read.
lock = threading.RLock()
_state: Dict[str, Any] = {"at": 0.0, "data": None, "metrics": {}}  # metrics: id -> tasks we added it to


def _fetch() -> Optional[Dict[str, Any]]:
    if not ADMIN_URL and _client is None:
        return None
    try:
        r = (_client or httpx).get(f"{'' if _client else ADMIN_URL}/admin/catalog", timeout=2.0)
        r.raise_for_status()
        return r.json()
    except (httpx.HTTPError, ValueError) as e:
        logger.warning(f"Admin catalog unavailable, keeping the last known one: {e}")
        return _state["data"]


def _apply_components(catalog: Dict[str, Dict[str, Any]], components: List[Dict[str, Any]]) -> None:
    for t in [t for t in catalog if t.startswith("custom.")]:
        del catalog[t]
    for c in components:
        if str(c.get("type", "")).startswith("custom."):
            catalog[c["type"]] = c


def _metric_enums(catalog: Dict[str, Dict[str, Any]]) -> List[List[str]]:
    """primary_metric enums of the node param schemas (train.model, train.tune) — checked by V4."""
    out = []
    for nt in catalog.values():
        enum = ((nt.get("params_schema") or {}).get("properties") or {}).get("primary_metric", {}).get("enum")
        if isinstance(enum, list):
            out.append(enum)
    return out


def _apply_metrics(catalog: Dict[str, Dict[str, Any]], metrics: List[Dict[str, Any]]) -> None:
    enums = _metric_enums(catalog)
    for mid, tasks in _state["metrics"].items():  # undo what the previous sync added
        for enum in enums:
            if mid in enum:
                enum.remove(mid)
        contracts.METRICS.pop(mid, None)
        contracts.MINIMIZE_METRICS.discard(mid)
        for t in tasks:
            lst = contracts.PIPELINE_TYPES[t]["metrics"]
            if mid in lst:
                lst.remove(mid)
    added: Dict[str, List[str]] = {}
    for m in metrics:
        if m["id"] in contracts.METRICS:
            continue  # never shadow a built-in metric
        contracts.METRICS[m["id"]] = {"id": m["id"], "label": m["label"], "direction": m["direction"]}
        if m["direction"] == "minimize":
            contracts.MINIMIZE_METRICS.add(m["id"])
        added[m["id"]] = [t for t in m.get("task", []) if t in contracts.PIPELINE_TYPES]
        for t in added[m["id"]]:
            contracts.PIPELINE_TYPES[t]["metrics"].append(m["id"])
        for enum in enums:
            enum.append(m["id"])
    _state["metrics"] = added


def sync(catalog: Dict[str, Dict[str, Any]], force: bool = False) -> None:
    """Refreshes custom node types and metrics (in place: CATALOG and the contracts lists are shared module state)."""
    with lock:
        if not force and time.monotonic() - _state["at"] < CACHE_S:
            return
        data = _fetch()
        _state["at"] = time.monotonic()
        if data is None or (data == _state["data"] and not force):
            return  # unchanged: don't remove and re-add entries that other request threads may be reading
        _state["data"] = data
        _apply_components(catalog, data.get("components") or [])
        _apply_metrics(catalog, data.get("metrics") or [])


def component(node_type: str) -> Optional[Dict[str, Any]]:
    for c in (_state["data"] or {}).get("components") or []:
        if c.get("type") == node_type:
            return c
    return None
