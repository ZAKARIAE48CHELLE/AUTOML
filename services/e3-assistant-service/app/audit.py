"""Decision audit (AuditEvent), persisted in E3's database (table audit_events) and shared by the routes
and the tool dispatcher. Tool invocations themselves are also persisted in `tool_invocations`."""
import datetime
import logging
import uuid
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _naive_utc(dt: datetime.datetime) -> datetime.datetime:
    return dt.astimezone(datetime.timezone.utc).replace(tzinfo=None) if dt.tzinfo else dt


def _as_dict(r) -> Dict[str, Any]:
    return {"id": r.id, "project_id": r.project_id, "actor": {"type": r.actor_type, "id": r.actor_id},
            "ts": r.ts.replace(tzinfo=datetime.timezone.utc).isoformat(), "action": r.action,
            "resource_ref": r.resource_ref, "outcome": r.outcome, "reason": r.reason,
            "approval_id": r.approval_id, "request_id": r.request_id}


def record(project_id: str, action: str, *, actor_type: str = "assistant", actor_id: str = "e3-assistant",
           resource_ref: Optional[str] = None, outcome: str = "ok", reason: Optional[str] = None,
           request_id: Optional[str] = None, approval_id: Optional[str] = None) -> Dict[str, Any]:
    from .database import SessionLocal
    from .models import AuditEventModel
    row = AuditEventModel(id=f"aud_{uuid.uuid4().hex[:12]}", project_id=project_id, actor_type=actor_type,
                          actor_id=actor_id, ts=_naive_utc(datetime.datetime.now(datetime.timezone.utc)),
                          action=action, resource_ref=resource_ref, outcome=outcome, reason=reason,
                          approval_id=approval_id, request_id=request_id or f"req_{uuid.uuid4().hex[:8]}")
    ev = _as_dict(row)
    try:
        with SessionLocal() as db:
            db.add(row)
            db.commit()
    except Exception as e:  # the audit must never break the action it records
        logger.warning(f"audit event not persisted ({action}): {e}")
    return ev


def events(project_id: str, *, action: Optional[str] = None, actor_type: Optional[str] = None,
           request_id: Optional[str] = None, outcome: Optional[str] = None,
           since: Optional[datetime.datetime] = None, limit: int = 500) -> List[Dict[str, Any]]:
    """Events of a project, oldest first (the newest `limit`)."""
    from .database import SessionLocal
    from .models import AuditEventModel as A
    with SessionLocal() as db:
        q = db.query(A).filter(A.project_id == project_id)
        for col, val in ((A.action, action), (A.actor_type, actor_type), (A.request_id, request_id), (A.outcome, outcome)):
            if val is not None:
                q = q.filter(col == val)
        if since is not None:
            q = q.filter(A.ts >= _naive_utc(since))
        rows = q.order_by(A.ts.desc(), A.id.desc()).limit(limit).all()
    return [_as_dict(r) for r in reversed(rows)]


def latest(project_id: str) -> Optional[Dict[str, Any]]:
    ev = events(project_id, limit=1)
    return ev[0] if ev else None


# Only in E4's own journal (GET /audit): the approvals and executions read below don't show them.
JOURNAL_ACTIONS = ("validation_run", "final_test_run", "model_promoted", "export_created")


def _journal_events(clients, project_id: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    try:
        rows = [x for action in JOURNAL_ACTIONS
                for x in clients.call("E4", "GET", "/audit", params={"project_id": project_id, "action": action, "limit": 1000})]
    except Exception as e:   # noqa: BLE001 - an E4 without the journal still gives its approvals and executions
        logger.warning(f"studio journal unavailable: {e}")
        return out
    for x in rows:
        details = x.get("details") or {}
        out.append({"id": f"studio_{x['id']}", "project_id": project_id, "source": "studio",
                    "actor": {"type": "user", "id": x.get("actor") or "user"}, "ts": x.get("ts") or "", "action": x["action"],
                    "resource_ref": (x.get("subject") or {}).get("id"), "outcome": "ok",
                    "reason": " · ".join(f"{k} {v}" for k, v in details.items() if k != "approval_id"),
                    "approval_id": details.get("approval_id"), "request_id": x["id"]})
    return out


def studio_events(clients, project_id: str) -> List[Dict[str, Any]]:
    """The project's Studio validations, approvals, executions, final tests, promotions and exports, read from E4 (read-only) as audit events with source=studio.
    Best effort: if E4 can't be reached the page still shows the assistant's own events."""
    out: List[Dict[str, Any]] = []
    try:
        # shortcut: GET /approvals has no project filter, so E3 filters the full list; ask E4 for ?project_id= if it grows
        approvals = [a for a in clients.list_approvals() if a.get("project_id") == project_id]
        executions = clients.call("E4", "GET", "/executions", params={"project_id": project_id})
    except Exception as e:   # noqa: BLE001 - an unreachable E4 must not break the audit page
        logger.warning(f"studio audit events unavailable: {e}")
        return out
    for a in approvals:
        what = f"{', '.join(a.get('operation_classes') or [])} · nœuds {', '.join(a.get('node_ids') or []) or '—'}"
        out.append({"id": f"studio_{a['id']}", "project_id": project_id, "source": "studio",
                    "actor": {"type": "user", "id": a.get("user_id") or "user"}, "ts": a.get("created_at") or "",
                    "action": "approval_revoked" if a.get("status") == "revoked" else "approval_created",
                    "resource_ref": a.get("workflow_version_id"), "outcome": "ok",
                    "reason": f"{what} ({a.get('method') or a.get('scope') or 'approbation'})",
                    "approval_id": a["id"], "request_id": a["id"]})
    for x in executions:
        actor = {"type": "user", "id": x.get("requested_by") or "user"}
        base = {"project_id": project_id, "source": "studio", "actor": actor, "resource_ref": x["id"], "request_id": x["id"]}
        out.append({**base, "id": f"studio_{x['id']}_req", "ts": x.get("created_at") or "", "action": "execution_requested",
                    "outcome": "ok", "reason": f"workflow {x.get('workflow_id')} · version {x.get('workflow_version_id')}",
                    "approval_id": (x.get("approval_ids") or [None])[0]})
        if x.get("finished_at"):
            failed = [n["node_id"] for n in x.get("node_runs") or [] if n.get("status") == "failed"]
            out.append({**base, "id": f"studio_{x['id']}_end", "ts": x["finished_at"], "action": "execution_finished",
                        "outcome": "ok" if x.get("status") == "succeeded" else "error",
                        "reason": f"statut {x.get('status')}" + (f" · nœuds en échec : {', '.join(failed)}" if failed else "")})
    return out + _journal_events(clients, project_id)
