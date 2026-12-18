"""WP03: the decision audit is persisted (table audit_events) and read back by GET /assistant/audit."""
import datetime

from fastapi.testclient import TestClient

from app import audit
from app.database import SessionLocal
from app.models import AuditEventModel


def test_record_is_written_to_the_database_and_read_back():
    ev = audit.record("p_audit", "tool_invoked", resource_ref="create_workflow", request_id="turn_a1")
    with SessionLocal() as db:   # what a restarted E3 would see
        row = db.get(AuditEventModel, ev["id"])
    assert row is not None and row.action == "tool_invoked" and row.request_id == "turn_a1"
    assert audit.latest("p_audit")["id"] == ev["id"]


def test_filters_order_and_limit():
    p = "p_audit_filters"
    audit.record(p, "mode_changed", actor_type="user", actor_id="u1", resource_ref="auto")
    audit.record(p, "tool_refused", outcome="refused", reason="non", request_id="turn_f")
    audit.record(p, "execution_requested", resource_ref="exec_1", request_id="turn_f")
    assert [e["action"] for e in audit.events(p)] == ["mode_changed", "tool_refused", "execution_requested"]
    assert [e["action"] for e in audit.events(p, actor_type="user")] == ["mode_changed"]
    assert [e["action"] for e in audit.events(p, request_id="turn_f", outcome="ok")] == ["execution_requested"]
    assert [e["action"] for e in audit.events(p, limit=1)] == ["execution_requested"]
    future = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=5)
    assert audit.events(p, since=future) == []
    assert audit.events("p_other_project") == []


def test_audit_endpoint_reads_the_persisted_log():
    import app.main as main
    with TestClient(main.app) as c:
        assert c.put("/assistant/mode", json={"project_id": "p_audit_api", "mode": "expert"}).status_code == 200
        audit.record("p_audit_api", "tool_invoked", request_id="turn_api")
        r = c.get("/assistant/audit", params={"project_id": "p_audit_api"})
        assert r.status_code == 200
        assert [(e["action"], e["actor"]["type"]) for e in r.json()] == [("mode_changed", "user"), ("tool_invoked", "assistant")]
        assert r.json()[0]["resource_ref"] == "expert" and r.json()[0]["ts"].endswith("+00:00")
        assert [e["action"] for e in c.get("/assistant/audit", params={"project_id": "p_audit_api", "request_id": "turn_api"}).json()] == ["tool_invoked"]
        assert c.get("/assistant/audit", params={"project_id": "p_audit_api", "limit": 0}).status_code == 422
