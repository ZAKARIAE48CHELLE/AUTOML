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


class _StubE4:
    """E4's existing read endpoints: GET /approvals (every project), GET /executions?project_id= and GET /audit?action=."""
    def __init__(self, fail=False, journal=()):
        self.fail, self.journal = fail, journal

    def list_approvals(self):
        if self.fail:
            raise RuntimeError("E4 down")
        return [{"id": "appr_1", "project_id": "p_st", "user_id": "u1", "workflow_version_id": "wfv_1", "status": "active",
                 "operation_classes": ["L2"], "node_ids": ["n4"], "method": "explicit_click", "created_at": "2026-12-19T10:00:01Z"},
                {"id": "appr_x", "project_id": "p_other", "created_at": "2026-12-19T10:00:00Z"}]

    def call(self, owner, method, path, params=None, **_):
        if path == "/audit":
            assert params["project_id"] == "p_st"
            if self.journal is None:
                raise RuntimeError("no journal")
            return [x for x in self.journal if x["action"] == params["action"]]
        assert (owner, method, path, params) == ("E4", "GET", "/executions", {"project_id": "p_st"})
        return [{"id": "exec_1", "workflow_id": "wf_1", "workflow_version_id": "wfv_1", "approval_ids": ["appr_1"],
                 "status": "failed", "requested_by": "u1", "created_at": "2026-12-19T10:00:02Z",
                 "finished_at": "2026-12-19T10:00:09Z", "node_runs": [{"node_id": "n8", "status": "failed"}]}]


def test_studio_approvals_and_executions_become_audit_events_of_that_project_only():
    evs = audit.studio_events(_StubE4(), "p_st")
    assert [(e["action"], e["resource_ref"], e["outcome"]) for e in evs] == [
        ("approval_created", "wfv_1", "ok"), ("execution_requested", "exec_1", "ok"), ("execution_finished", "exec_1", "error")]
    assert {e["source"] for e in evs} == {"studio"} and "n8" in evs[-1]["reason"]
    assert audit.studio_events(_StubE4(fail=True), "p_st") == []     # E4 down: the page keeps the assistant's events


def test_final_tests_promotions_and_exports_come_from_the_studio_journal():
    """The page offers these three filters, but E3 only read approvals and executions: they never had a row."""
    journal = [{"id": "ft_exec_1_n7", "action": "final_test_run", "project_id": "p_st", "actor": "u1", "ts": "2026-12-26T14:55:00Z",
                "subject": {"kind": "Execution", "id": "exec_1"}, "details": {"node_id": "n7"}},
               {"id": "aud_1", "action": "model_promoted", "project_id": "p_st", "actor": "u1", "ts": "2026-12-26T14:58:00Z",
                "subject": {"kind": "ModelVersion", "id": "mv_1"}, "details": {"alias": "staging", "approval_id": "appr_9"}},
               {"id": "aud_2", "action": "export_created", "project_id": "p_st", "actor": "u1", "ts": "2026-12-26T14:57:00Z",
                "subject": {"kind": "Export", "id": "exp_1"}, "details": {"execution_id": "exec_1", "include_data": False}}]
    evs = {e["action"]: e for e in audit.studio_events(_StubE4(journal=journal), "p_st")}
    assert (evs["final_test_run"]["resource_ref"], evs["final_test_run"]["reason"]) == ("exec_1", "node_id n7")
    assert (evs["model_promoted"]["resource_ref"], evs["model_promoted"]["approval_id"]) == ("mv_1", "appr_9")
    assert "staging" in evs["model_promoted"]["reason"] and evs["export_created"]["resource_ref"] == "exp_1"
    assert {e["source"] for e in evs.values()} == {"studio"}
    # E4 without the journal: approvals and executions are still shown
    assert len(audit.studio_events(_StubE4(journal=None), "p_st")) == 3


def test_audit_route_merges_both_sources_sorted_and_filters_by_source(monkeypatch):
    from app import main
    monkeypatch.setattr(main, "CLIENTS", _StubE4())
    audit.record("p_st", "mode_changed", actor_type="user", actor_id="u1", resource_ref="auto")   # now, after the stub's times
    c = TestClient(main.app)
    rows = c.get("/assistant/audit", params={"project_id": "p_st"}).json()
    assert [(r["source"], r["action"]) for r in rows] == [("studio", "approval_created"), ("studio", "execution_requested"),
                                                          ("studio", "execution_finished"), ("assistant", "mode_changed")]
    assert {r["source"] for r in c.get("/assistant/audit", params={"project_id": "p_st", "source": "assistant"}).json()} == {"assistant"}
    only = c.get("/assistant/audit", params={"project_id": "p_st", "action": "execution_finished"}).json()
    assert [r["request_id"] for r in only] == ["exec_1"]


def test_studio_validations_come_from_the_journal():
    """Browser test 2026-12-26: E4 journals every validation, but the Audit page had 0 validation_run rows."""
    journal = [{"id": "aud_v1", "action": "validation_run", "project_id": "p_st", "actor": "u1", "ts": "2026-12-26T15:00:00Z",
                "subject": {"kind": "WorkflowVersion", "id": "wfv_1"},
                "details": {"content_hash": "sha256:ab", "catalog_version": "1.4.0", "status": "valid"}}]
    ev = next(e for e in audit.studio_events(_StubE4(journal=journal), "p_st") if e["action"] == "validation_run")
    assert ev["resource_ref"] == "wfv_1" and "status valid" in ev["reason"] and ev["source"] == "studio"
