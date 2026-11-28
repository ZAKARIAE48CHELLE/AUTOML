"""Decision audit (DecisionAudit view over AuditEvent) shared by the routes and the tool dispatcher.

Kept in memory like the rest of E3 for now (WP3 moves it to Postgres); tool invocations themselves are
also persisted in the `tool_invocations` table (see tools/dispatcher.py).
"""
import datetime
import uuid
from typing import Any, Dict, List, Optional

AUDIT_LOG: List[Dict[str, Any]] = [
    {
        "id": "aud_01",
        "project_id": "p_churn",
        "actor": {"type": "user", "id": "u_dev1"},
        "ts": "2026-11-05T10:05:00Z",
        "action": "dataset_imported",
        "resource_ref": "ds_churn",
        "outcome": "ok",
        "request_id": "req_init_01",
    }
]


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def record(project_id: str, action: str, *, actor_type: str = "assistant", actor_id: str = "e3-assistant",
           resource_ref: Optional[str] = None, outcome: str = "ok", reason: Optional[str] = None,
           request_id: Optional[str] = None) -> Dict[str, Any]:
    ev = {"id": f"aud_{uuid.uuid4().hex[:8]}", "project_id": project_id,
          "actor": {"type": actor_type, "id": actor_id}, "ts": now_iso(), "action": action,
          "resource_ref": resource_ref, "outcome": outcome, "reason": reason,
          "request_id": request_id or f"req_{uuid.uuid4().hex[:8]}"}
    AUDIT_LOG.append(ev)
    return ev
