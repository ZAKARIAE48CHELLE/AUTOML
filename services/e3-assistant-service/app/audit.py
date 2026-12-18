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
