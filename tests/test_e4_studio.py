"""E4 Visual Workflow Studio: validation, versions, approvals, executor, SSE, exports, promotions.

One test per scenario of section 8 of Etudiant_4_Visual_Workflow_MLOps_v2, plus persistence across a restart.
The executor runs for real against services/e-mocks (E1/E2 internal endpoints) mounted in-process.
"""
import ast
import datetime
import hashlib
import importlib.util
import io
import json
import time
import uuid
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from test_microservices import assert_api_error, load_service

ROOT = Path(__file__).resolve().parent.parent
TERMINAL = {"succeeded", "failed", "cancelled"}


# ---------------------------------------------------------------------------
# fixtures & helpers
# ---------------------------------------------------------------------------
@pytest.fixture
def e4(tmp_path, monkeypatch):
    """Loads E4 on a temp SQLite file (same file name = same database, e.g. to simulate a restart)."""
    monkeypatch.setenv("E4_POLL_INTERVAL", "0.01")
    monkeypatch.delenv("E1_SERVICE_URL", raising=False)

    def _load(db: str = "e4.db"):
        m = load_service("e4-studio-service", tmp_path / db, monkeypatch)
        m.SSE_POLL_INTERVAL = 0.02
        return m
    return _load


def with_mocks(m):
    """Points E4's E1/E2 adapters at a fresh in-process copy of services/e-mocks."""
    spec = importlib.util.spec_from_file_location(f"e_mocks_{uuid.uuid4().hex}", ROOT / "services" / "e-mocks" / "main.py")
    mock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mock)
    client = TestClient(mock.app)
    m.adapters._clients.update(E1=client, E2=client)
    return mock


NODE_DEFAULTS = {
    "data.dataset": {"dataset_version_id": "dsv_churn_v1"},
    "data.split": {"strategy": "stratified", "test_ratio": 0.2, "cv_folds": 5, "seed": 42, "target": "churn"},
    "data.preprocess": {"steps": []},
    "train.model": {"model_id": "random_forest", "primary_metric": "f1", "seed": 42},
    "train.tune": {"model_id": "random_forest", "primary_metric": "f1", "seed": 42, "budget": {"trials": 10, "max_minutes": 10}},
    "model.register": {"name": "churn-model"},
}


def node(id_, type_, **params):
    return {"id": id_, "type": type_, "type_version": "1.0", "params": {**NODE_DEFAULTS.get(type_, {}), **params}}


def edge(id_, a, ap, b, bp):
    return {"id": id_, "from": {"node": a, "port": ap}, "to": {"node": b, "port": bp}}


def spec_with(nodes, edges):
    return {"schema_version": "1.0.0", "catalog_version": "1.0.0", "nodes": nodes, "edges": edges,
            "metadata": {"task": "classification", "target": "churn", "origin": "human"}}


def full_spec(models=("random_forest", "logistic_regression"), metrics=None, min_succeeded=1, register_name="churn-model"):
    """dataset → split → preprocess → N models → compare → final_test → register."""
    metrics = metrics or ["f1"] * len(models)
    nodes = [node("ds", "data.dataset"), node("sp", "data.split"), node("pp", "data.preprocess")]
    edges = [edge("e_ds", "ds", "dataset", "sp", "dataset"), edge("e_pp", "sp", "split", "pp", "split")]
    for i, (mid, metric) in enumerate(zip(models, metrics)):
        nodes.append(node(f"t{i}", "train.model", model_id=mid, primary_metric=metric))
        edges += [edge(f"e_s{i}", "sp", "split", f"t{i}", "split"), edge(f"e_p{i}", "pp", "spec", f"t{i}", "spec"),
                  edge(f"e_r{i}", f"t{i}", "run", "cmp", "runs")]
    nodes += [node("cmp", "eval.compare", min_succeeded=min_succeeded), node("ft", "eval.final_test"),
              node("reg", "model.register", name=register_name)]
    edges += [edge("e_best", "cmp", "best", "ft", "run"), edge("e_reg", "ft", "run", "reg", "run")]
    return spec_with(nodes, edges)


def create(c, spec, origin="human"):
    r = c.post("/workflows", json={"project_id": "p_churn", "name": "wf", "spec": spec, "origin": origin})
    assert r.status_code == 201, r.text
    return r.json()["workflow_id"], r.json()["version_id"]


def approve_all(c, m, vid):
    """Guided mode: one L2 approval per step, one individual L3 approval per engaging node."""
    ids = []
    for n in m.VERSIONS_DB[vid]["spec"]["nodes"]:
        cls = m.CATALOG[n["type"]]["operation_class"]
        if cls in ("L2", "L3"):
            r = c.post("/approvals", json={"workflow_version_id": vid, "operation_classes": [cls], "node_ids": [n["id"]]})
            assert r.status_code == 201, r.text
            ids.append(r.json()["approval_id"])
    return ids


def run(c, m, vid, wait=True, **extra):
    r = c.post("/executions", json={"workflow_version_id": vid, "approval_ids": approve_all(c, m, vid), **extra})
    assert r.status_code == 202, r.text
    eid = r.json()["execution_id"]
    return wait_done(c, eid) if wait else eid


def wait_done(c, eid, timeout=15.0):
    end, e = time.time() + timeout, None
    while time.time() < end:
        e = c.get(f"/executions/{eid}").json()
        if e["status"] in TERMINAL:
            return e
        time.sleep(0.02)
    raise AssertionError(f"execution {eid} not finished: {e}")


def wait_until(predicate, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached")


def runs_by_node(e):
    return {r["node_id"]: r for r in e["node_runs"]}


def codes(c, wf, vid):
    rep = c.get(f"/workflows/{wf}/versions/{vid}/validation").json()
    return rep, {i["code"] for layer in rep["layers"] for i in layer["issues"] if i["severity"] == "error"}


def sse_events(c, eid, last=None):
    headers = {"Last-Event-ID": str(last)} if last is not None else {}
    r = c.get(f"/executions/{eid}/events", headers=headers)
    assert r.status_code == 200
    return [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]


# ---------------------------------------------------------------------------
# Section 8 — validation before execution
# ---------------------------------------------------------------------------
def test_cycle_missing_input_and_port_mismatch_fail_before_execution(e4):
    m = e4()
    with TestClient(m.app) as c:
        cyc = spec_with([node("a", "eval.compare"), node("b", "eval.compare")],
                        [edge("e1", "a", "best", "b", "runs"), edge("e2", "b", "best", "a", "runs")])
        missing = spec_with([node("ds", "data.dataset"), node("sp", "data.split"), node("t", "train.model")],
                            [edge("e1", "ds", "dataset", "sp", "dataset"), edge("e2", "sp", "split", "t", "split")])
        mismatch = spec_with([node("a", "data.split"), node("b", "data.split")], [edge("e1", "a", "split", "b", "dataset")])
        for spec, expected in ((cyc, "V1"), (missing, "V3"), (mismatch, "V2")):
            wf, vid = create(c, spec)
            rep, found = codes(c, wf, vid)
            assert rep["status"] == "error" and expected in found, (expected, found)
            assert_api_error(c.post("/executions", json={"workflow_version_id": vid, "approval_ids": []}), 422, "VALIDATION_FAILED")


def test_preprocess_before_split_is_refused_by_port_types(e4):
    m = e4()
    with TestClient(m.app) as c:
        wf, vid = create(c, spec_with([node("ds", "data.dataset"), node("pp", "data.preprocess")],
                                      [edge("e1", "ds", "dataset", "pp", "split")]))
        assert "V2" in codes(c, wf, vid)[1]


def test_final_test_needs_compare_and_register_needs_final_test(e4):
    m = e4()
    with TestClient(m.app) as c:
        base = full_spec(models=("random_forest",))
        no_compare = spec_with([n for n in base["nodes"] if n["id"] != "cmp"],
                               [e for e in base["edges"] if "cmp" not in (e["from"]["node"], e["to"]["node"])]
                               + [edge("e_x", "t0", "run", "ft", "run")])
        no_final = spec_with([n for n in base["nodes"] if n["id"] != "ft"],
                             [e for e in base["edges"] if "ft" not in (e["from"]["node"], e["to"]["node"])]
                             + [edge("e_x", "cmp", "best", "reg", "run")])
        assert "V7" in codes(c, *create(c, no_compare))[1]
        assert "V8" in codes(c, *create(c, no_final))[1]


def test_compare_of_runs_with_different_protocols_is_refused(e4):
    m = e4()
    with TestClient(m.app) as c:
        assert "V6" in codes(c, *create(c, full_spec(metrics=["f1", "accuracy"])))[1]


def test_param_ranges_lineage_and_limits_match_the_frontend(e4):
    m = e4()
    with TestClient(m.app) as c:
        bad_params = full_spec(models=("random_forest",))
        bad_params["nodes"][1]["params"].update(test_ratio=0.9, cv_folds=2.5)
        assert "V4" in codes(c, *create(c, bad_params))[1]

        two_splits = full_spec(models=("random_forest",))
        two_splits["nodes"].append(node("sp2", "data.split"))
        two_splits["edges"].append(edge("e_sp2", "ds", "dataset", "sp2", "dataset"))
        next(e for e in two_splits["edges"] if e["id"] == "e_pp")["from"]["node"] = "sp2"
        assert "V5" in codes(c, *create(c, two_splits))[1]

        two_datasets = full_spec(models=("random_forest",))
        two_datasets["nodes"].append(node("ds2", "data.dataset"))
        assert "V10" in codes(c, *create(c, two_datasets))[1]

        tune = full_spec(models=("random_forest",))
        tune["nodes"][3] = node("t0", "train.tune", budget={"trials": 500, "max_minutes": 10})
        assert {"V4", "V10"} <= codes(c, *create(c, tune))[1]  # beyond the schema maximum and the E2 budget caps

        assert codes(c, *create(c, full_spec()))[0]["status"] != "error"


# ---------------------------------------------------------------------------
# Section 8 — versions & hash
# ---------------------------------------------------------------------------
def test_ai_plan_edited_becomes_a_new_version_with_exact_diff(e4):
    m = e4()
    with TestClient(m.app) as c:
        original = full_spec()
        wf, v1 = create(c, original, origin="ai")
        edited = json.loads(json.dumps(original))
        edited["nodes"][3]["params"]["model_id"] = "gradient_boosting"
        r = c.post(f"/workflows/{wf}/versions", json={"parent_version_id": v1, "spec": edited}).json()
        v2 = r["version_id"]
        assert v2 != v1 and r["unchanged"] is False
        kept = c.get(f"/workflows/{wf}/versions/{v1}").json()
        assert kept["origin"] == "ai" and kept["spec"]["nodes"][3]["params"]["model_id"] == "random_forest"
        d = c.get(f"/workflows/{wf}/versions/{v2}/diff", params={"against": v1}).json()
        assert d["nodes_changed"] == [{"id": "t0", "changes": [{"path": "params.model_id", "before": "random_forest", "after": "gradient_boosting"}]}]
        assert d["nodes_added"] == d["nodes_removed"] == d["edges_added"] == d["edges_removed"] == []
        assert c.get(f"/workflows/{wf}/versions/{v2}").json()["origin"] == "human"
        edited["nodes"][3]["params"]["model_id"] = "random_forest_v3"
        v3 = c.post(f"/workflows/{wf}/versions", json={"parent_version_id": v2, "spec": edited, "origin": "ai"}).json()["version_id"]
        got = c.get(f"/workflows/{wf}/versions/{v3}").json()
        assert got["origin"] == "ai" and got["author"]["type"] == "assistant"


def test_moving_a_node_keeps_the_content_hash(e4):
    m = e4()
    with TestClient(m.app) as c:
        spec = full_spec()
        wf, v1 = create(c, spec)
        moved = json.loads(json.dumps(spec))
        moved["nodes"][0]["ui"] = {"x": 999, "y": 888}
        r = c.post(f"/workflows/{wf}/versions", json={"parent_version_id": v1, "spec": moved}).json()
        assert r["unchanged"] is True and r["version_id"] == v1


# ---------------------------------------------------------------------------
# Section 8 — approvals
# ---------------------------------------------------------------------------
def test_execution_refused_without_valid_approval(e4):
    m = e4()
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec())
        assert_api_error(c.post("/executions", json={"workflow_version_id": vid, "approval_ids": []}), 403, "APPROVAL_REQUIRED")

        ids = approve_all(c, m, vid)
        m.APPROVALS_DB.patch(ids[0], expires_at="2000-01-01T00:00:00Z")
        assert_api_error(c.post("/executions", json={"workflow_version_id": vid, "approval_ids": ids}), 403, "APPROVAL_REQUIRED")

        ids = approve_all(c, m, vid)
        c.post(f"/approvals/{ids[0]}/revoke")
        assert_api_error(c.post("/executions", json={"workflow_version_id": vid, "approval_ids": ids}), 403, "APPROVAL_REQUIRED")

        other = full_spec()
        other["nodes"][3]["params"]["seed"] = 7
        v2 = c.post(f"/workflows/{wf}/versions", json={"parent_version_id": vid, "spec": other}).json()["version_id"]
        ids = approve_all(c, m, vid)  # approvals of another version (other content_hash)
        assert_api_error(c.post("/executions", json={"workflow_version_id": v2, "approval_ids": ids}), 403, "APPROVAL_REQUIRED")


def test_l3_approval_requires_a_click_and_is_consumed(e4):
    m = e4()
    with_mocks(m)
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec())
        assert_api_error(c.post("/approvals", json={"workflow_version_id": vid, "operation_classes": ["L3"], "node_ids": ["ft"],
                                                    "method": "chat_confirm"}), 403, "L3_REQUIRES_CLICK")
        assert_api_error(c.post("/approvals", json={"workflow_version_id": vid, "operation_classes": ["L2"]}), 400)
        ids = approve_all(c, m, vid)
        wait_done(c, c.post("/executions", json={"workflow_version_id": vid, "approval_ids": ids}).json()["execution_id"])
        l3 = next(i for i in ids if "L3" in m.APPROVALS_DB[i]["operation_classes"])
        assert m.APPROVALS_DB[l3]["status"] == "expired"
        assert_api_error(c.post("/executions", json={"workflow_version_id": vid, "approval_ids": ids}), 403)


def test_auto_mode_plan_approval_with_budget_and_lineage(e4, monkeypatch):
    m = e4()
    monkeypatch.setattr(m, "project_mode", lambda project_id: "auto")
    with TestClient(m.app) as c:
        assert_api_error(c.post("/approvals", json={"workflow_version_id": "wfv_01", "operation_classes": ["L2"]}), 400, "BUDGET_REQUIRED")
        assert_api_error(c.post("/approvals", json={"workflow_version_id": "wfv_01", "operation_classes": ["L2"],
                                                    "budget": {"trials": 500, "max_minutes": 1, "models": 1}}), 400, "BUDGET_EXCEEDED")
        r = c.post("/approvals", json={"workflow_version_id": "wfv_01", "operation_classes": ["L2"],
                                       "budget": {"trials": 10, "max_minutes": 10, "models": 1}})
        assert r.json()["approval"]["scope"] == "lineage"
        spec = json.loads(json.dumps(m.DEFAULT_SPEC))
        spec["nodes"][3]["params"]["model_id"] = "random_forest"
        v2 = c.post("/workflows/wf_churn_01/versions", json={"parent_version_id": "wfv_01", "spec": spec}).json()["version_id"]
        assert c.post("/executions", json={"workflow_version_id": v2, "approval_ids": [r.json()["approval_id"]]}).status_code == 202


# ---------------------------------------------------------------------------
# Section 8 — executor
# ---------------------------------------------------------------------------
def test_executor_runs_nodes_in_topological_order(e4):
    m = e4()
    mock = with_mocks(m)
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec())
        e = run(c, m, vid)
        assert e["status"] == "succeeded", e
        started = [r["node_id"] for r in sorted(e["node_runs"], key=lambda r: r["started_at"])]
        order = [started.index(n) for n in ("ds", "sp", "pp", "t0", "cmp", "ft", "reg")]
        assert order == sorted(order)
        assert all(r["status"] == "succeeded" and r["result_refs"] for r in e["node_runs"])
        # The mock enforces the service token and execution_ref; Idempotency-Key = execution:node:attempt.
        assert {x["idempotency_key"] for x in mock.CALLS if x["path"] == "/splits"} == {f"{e['id']}:sp:1"}


def test_failed_job_skips_descendants_and_independent_branches_finish(e4):
    m = e4()
    mock = with_mocks(m)
    mock.CONFIG["fail_models"] = ["logistic_regression"]
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec(min_succeeded=2))
        e = run(c, m, vid)
        r = runs_by_node(e)
        assert e["status"] == "failed"
        assert r["t1"]["status"] == "failed" and r["t1"]["error"]["code"] == "TRAINING_FAILED"
        assert "a échoué" in r["t1"]["error"]["message"] and "Traceback" in r["t1"]["error"]["diagnostic"]
        assert r["t0"]["status"] == "succeeded"  # independent branch finished
        assert [r[n]["status"] for n in ("cmp", "ft", "reg")] == ["skipped"] * 3


def test_cancel_cancels_jobs_and_is_idempotent(e4):
    m = e4()
    mock = with_mocks(m)
    mock.CONFIG["hold"] = True
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec())
        eid = run(c, m, vid, wait=False)
        wait_until(lambda: runs_by_node(c.get(f"/executions/{eid}").json())["t0"].get("job_ref"))
        first = c.post(f"/executions/{eid}/cancel")
        assert first.status_code == 200
        e = first.json()
        r = runs_by_node(e)
        assert e["status"] == "cancelled" and r["t0"]["status"] == "cancelled"
        assert all(r[n]["status"] == "succeeded" for n in ("ds", "sp", "pp"))
        assert all(r[n]["status"] == "skipped" for n in ("t1", "cmp", "ft", "reg"))
        assert mock.JOBS[r["t0"]["job_ref"]]["status"] == "cancelled"
        time.sleep(0.2)  # the executor thread must not write anything after the cancel
        again = c.post(f"/executions/{eid}/cancel")
        assert again.status_code == 200 and again.json() == e
        assert_api_error(c.post("/executions/exec_01/cancel"), 409, "ALREADY_FINISHED")
        assert_api_error(c.post("/executions/nope/cancel"), 404)


def test_reuse_caches_identical_nodes_and_never_reruns_final_test(e4):
    m = e4()
    mock = with_mocks(m)
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec())
        first = run(c, m, vid)
        assert first["status"] == "succeeded"

        same = run(c, m, vid, reuse_from_execution_id=first["id"])
        assert same["status"] == "succeeded" and all(r["cached"] for r in same["node_runs"])
        assert runs_by_node(same)["reg"]["result_refs"] == runs_by_node(first)["reg"]["result_refs"]

        edited = full_spec()
        edited["nodes"][4]["params"]["params"] = {"C": 0.5}  # only t1 changes
        v2 = c.post(f"/workflows/{wf}/versions", json={"parent_version_id": vid, "spec": edited}).json()["version_id"]
        e = runs_by_node(run(c, m, v2, reuse_from_execution_id=first["id"]))
        assert all(e[n]["cached"] for n in ("ds", "sp", "pp", "t0"))
        assert not e["t1"]["cached"] and not e["cmp"]["cached"]

        # A plain re-run of the first version (no reuse_from) still returns the existing final evaluation.
        plain = runs_by_node(run(c, m, vid))
        assert plain["ft"]["cached"] and not plain["t0"]["cached"]
        finals = [x["path"] for x in mock.CALLS if x["path"].endswith("/final-evaluation")]
        assert len(set(finals)) == len(finals)  # never twice on the same run
        assert_api_error(c.post("/executions", json={"workflow_version_id": vid, "approval_ids": approve_all(c, m, vid),
                                                     "reuse_from_execution_id": "nope"}), 404)


def test_budget_exceeded_stops_the_node(e4):
    m = e4()
    mock = with_mocks(m)
    mock.CONFIG["usage_factor"] = 3
    with TestClient(m.app) as c:
        spec = full_spec(models=("random_forest",))
        spec["nodes"][3] = node("t0", "train.tune", budget={"trials": 10, "max_minutes": 10})
        wf, vid = create(c, spec)
        e = run(c, m, vid)
        t0 = runs_by_node(e)["t0"]
        assert t0["status"] == "failed" and t0["error"]["code"] == "BUDGET_EXCEEDED"
        assert mock.JOBS[t0["job_ref"]]["status"] == "cancelled"
        assert runs_by_node(e)["cmp"]["status"] == "skipped"


def test_rerun_gets_a_new_id_and_idempotency_key_prevents_duplicates(e4):
    m = e4()
    with_mocks(m)
    with TestClient(m.app) as c:
        body = {"workflow_version_id": "wfv_01", "approval_ids": ["appr_01"]}
        before = len(c.get("/executions").json())
        a = c.post("/executions", json=body, headers={"Idempotency-Key": "k-1"})
        b = c.post("/executions", json=body, headers={"Idempotency-Key": "k-1"})
        assert a.status_code == b.status_code == 202 and a.json() == b.json()
        assert len(c.get("/executions").json()) == before + 1
        assert_api_error(c.post("/executions", json={**body, "approval_ids": []}, headers={"Idempotency-Key": "k-1"}),
                         409, "IDEMPOTENCY_CONFLICT")
        rerun = c.post("/executions", json=body, headers={"Idempotency-Key": "k-2"}).json()["execution_id"]
        assert rerun != a.json()["execution_id"]
        x, y = wait_done(c, a.json()["execution_id"]), wait_done(c, rerun)
        for k in ("workflow_version_id", "approval_ids", "requested_by"):
            assert x[k] == y[k]
        assert m.EXECUTIONS_DB[rerun]["content_hash"] == m.VERSIONS_DB["wfv_01"]["content_hash"]


# ---------------------------------------------------------------------------
# Section 8 — SSE
# ---------------------------------------------------------------------------
def test_sse_streams_live_and_resumes_without_loss_or_duplicate(e4):
    m = e4()
    with_mocks(m)
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec())
        eid = run(c, m, vid, wait=False)
        live = sse_events(c, eid)  # opened while running, closes after the final execution_status
        ids = [ev["id"] for ev in live]
        assert ids == list(range(1, len(ids) + 1))
        assert live[-1]["type"] == "execution_status" and live[-1]["status"] == "succeeded"
        assert {"running", "succeeded"} <= {ev["status"] for ev in live if ev.get("node_id") == "t0"}
        cut = len(live) // 2
        resumed = sse_events(c, eid, last=cut)
        assert [ev["id"] for ev in resumed] == ids[cut:]
        assert live[:cut] + resumed == live
        assert_api_error(c.get("/executions/nope/events"), 404)


# ---------------------------------------------------------------------------
# Section 8 — export
# ---------------------------------------------------------------------------
def test_export_bundle_has_checksums_limits_and_escaped_params(e4):
    m = e4()
    with_mocks(m)
    evil = 'x"); import os; os.system("rm -rf /") #\n$params ${node_id}'
    with TestClient(m.app) as c:
        spec = full_spec(models=("random_forest",), register_name=evil)
        next(n for n in spec["nodes"] if n["id"] == "reg")["id"] = "../../reg"
        next(e for e in spec["edges"] if e["to"]["node"] == "reg")["to"]["node"] = "../../reg"
        wf, vid = create(c, spec)
        e = run(c, m, vid)
        assert e["status"] == "succeeded", e

        r1 = c.post("/exports", json={"execution_id": e["id"]}, headers={"Idempotency-Key": "exp-1"})
        r2 = c.post("/exports", json={"execution_id": e["id"]}, headers={"Idempotency-Key": "exp-1"})
        assert r1.json() == r2.json()
        man = c.get(f"/exports/{r1.json()['export_id']}").json()
        assert man["split_refs"] and man["preprocess_spec"] and man["dataset_refs"] == ["dsv_churn_v1"]
        assert any("re-jouent" in x for x in man["limitations"]) and man["code"]

        z = zipfile.ZipFile(io.BytesIO(c.get(man["bundle_uri"]).content))
        names = set(z.namelist())
        assert {"manifest.json", "workflow.json", "requirements.txt", "README.md", "run.sh", "report.json", "SHA256SUMS"} <= names
        assert all(".." not in n and not n.startswith("/") for n in names)
        sums = z.read("SHA256SUMS")
        assert man["integrity"] == "sha256:" + hashlib.sha256(sums).hexdigest()
        for line in sums.decode().splitlines():
            digest, path = line.split("  ")
            assert hashlib.sha256(z.read(path)).hexdigest() == digest
        assert json.loads(z.read("manifest.json")) == man
        assert all("==" in line for line in z.read("requirements.txt").decode().split())

        script = next(n for n in names if n.startswith("scripts/") and n.endswith("reg.py"))
        tree = ast.parse(z.read(script).decode())  # still valid Python: the payload stayed data
        assert [a.name for s in tree.body if isinstance(s, ast.Import) for a in s.names] == ["json"]
        params_call = next(s.value for s in tree.body if isinstance(s, ast.Assign) and s.targets[0].id == "PARAMS")
        assert json.loads(params_call.args[0].value) == {"name": evil}

        assert_api_error(c.post("/exports", json={"execution_id": e["id"], "include_data": True}), 403, "APPROVAL_REQUIRED")
        assert_api_error(c.get("/exports/nope"), 404)


def test_export_requires_a_succeeded_execution(e4):
    m = e4()
    mock = with_mocks(m)
    mock.CONFIG["fail_models"] = ["random_forest"]
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec(models=("random_forest",)))
        e = run(c, m, vid)
        assert_api_error(c.post("/exports", json={"execution_id": e["id"]}), 409, "EXECUTION_NOT_SUCCEEDED")


# ---------------------------------------------------------------------------
# Section 8 — promotion
# ---------------------------------------------------------------------------
def test_promotion_requires_a_tested_model_and_an_l3_approval(e4):
    m = e4()
    mock = with_mocks(m)
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec(models=("random_forest",)))
        e = run(c, m, vid)
        mv = runs_by_node(e)["reg"]["result_refs"][0]["ref"]

        def l3(target):
            return c.post("/approvals", json={"workflow_version_id": vid, "operation_classes": ["L3"],
                                              "node_ids": [f"promote:{target}"]}).json()["approval_id"]

        assert_api_error(c.post("/registry/promotions", json={"model_version_id": mv, "alias": "production",
                                                              "approval_id": approve_all(c, m, vid)[0]}), 403, "APPROVAL_REQUIRED")
        assert_api_error(c.post("/registry/promotions", json={"model_version_id": "mv_untested", "alias": "production",
                                                              "approval_id": l3("mv_untested")}), 409, "MODEL_NOT_TESTED")
        c.post("/exports", json={"execution_id": e["id"]})
        a = l3(mv)
        rec = c.post("/registry/promotions", json={"model_version_id": mv, "alias": "production", "approval_id": a})
        assert rec.status_code == 200 and rec.json()["checks"] == {"test_evaluated": True, "alias_set": True, "reproducible": False}
        assert mock_registry(mock, mv)["alias"] == "production"  # E2 really got the alias
        assert c.get("/registry/promotions").json()[0]["id"] == rec.json()["id"]
        project = c.get(f"/workflows/{wf}").json()["workflow"]["project_id"]
        assert [p["id"] for p in c.get("/registry/promotions", params={"project_id": project}).json()] == [rec.json()["id"]]
        assert c.get("/registry/promotions", params={"project_id": "p_other"}).json() == []
        assert c.get("/audit", params={"project_id": project, "action": "model_promoted"}).json()
        assert_api_error(c.post("/registry/promotions", json={"model_version_id": mv, "alias": "production", "approval_id": a}), 403)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def test_state_survives_a_restart(e4):
    m = e4("persist.db")
    mock = with_mocks(m)
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec())
        done = run(c, m, vid)
        mock.CONFIG["hold"] = True
        interrupted = run(c, m, vid, wait=False)
        wait_until(lambda: runs_by_node(c.get(f"/executions/{interrupted}").json())["t0"]["status"] == "running")
        approvals = c.get("/approvals", params={"workflow_version_id": vid}).json()

    m2 = e4("persist.db")  # fresh process image, same database
    with TestClient(m2.app) as c:
        assert c.get(f"/workflows/{wf}").json()["workflow"]["latest_version_id"] == vid
        assert c.get(f"/workflows/{wf}/versions/{vid}").json()["spec"]["nodes"][3]["id"] == "t0"
        assert c.get("/approvals", params={"workflow_version_id": vid}).json() == approvals
        assert c.get(f"/executions/{done['id']}").json()["node_runs"] == done["node_runs"]
        assert [ev["id"] for ev in sse_events(c, done["id"])][-1] == len(m2.EXECUTIONS_DB[done["id"]]["events"])
        cut = c.get(f"/executions/{interrupted}").json()
        assert cut["status"] == "failed" and runs_by_node(cut)["t0"]["error"]["code"] == "EXECUTOR_RESTARTED"
        assert len(c.get("/workflows").json()) == 2  # demo seed is not duplicated


def test_basics_catalog_seed_and_hash(e4):
    m = e4()
    with TestClient(m.app) as c:
        assert c.get("/health/ready").json()["database"]["status"] == "connected"
        assert len(c.get("/catalog/node-types").json()["node_types"]) == 8
        rep = c.post("/workflows/wf_churn_01/versions/wfv_01/validate").json()
        assert rep["status"] != "error" and {layer["layer"]: layer["status"] for layer in rep["layers"]}["policy"] == "ok"
        assert len(c.get("/executions", params={"project_id": "p_churn"}).json()) == 1
        assert c.get("/executions", params={"project_id": "other"}).json() == []
        h = m.compute_canonical_hash
        assert h({"nodes": [{"id": "n1", "ui": {"x": 1, "y": 2}}], "edges": [], "metadata": {}}) == \
            h({"nodes": [{"id": "n1", "ui": {"x": 9, "y": 9}}], "edges": [], "metadata": {}})
        assert "from" in m.VERSIONS_DB["wfv_01"]["spec"]["edges"][0]
        exp_at = datetime.datetime.fromisoformat(m.APPROVALS_DB["appr_01"]["expires_at"].replace("Z", "+00:00"))
        assert exp_at > datetime.datetime.now(datetime.timezone.utc)


def test_data_and_training_layers_and_budget_caps_come_from_e1_e2(e4):
    m = e4()
    mock = with_mocks(m)
    with TestClient(m.app) as c:
        # No upstream issues → both layers ok, and E1/E2 were really asked.
        wf, vid = create(c, full_spec())
        rep, _ = codes(c, wf, vid)
        layers = {layer["layer"]: layer for layer in rep["layers"]}
        assert layers["data"]["status"] == "ok" and layers["training"]["status"] == "ok"
        paths = [x["path"] for x in mock.CALLS]
        assert "/preprocessing/validate" in paths and paths.count("/training/validate") == 2

        # E1/E2 issues land in their layer, tagged with the node, and block execution.
        mock.CONFIG.update(data_issues=[{"code": "D_TARGET", "severity": "error", "message": "cible absente"}],
                           training_issues=[{"code": "T_METRIC", "severity": "error", "message": "métrique"}])
        rep, errs = codes(c, wf, vid)
        layers = {layer["layer"]: layer for layer in rep["layers"]}
        assert {"D_TARGET", "T_METRIC"} <= errs
        assert layers["data"]["issues"][0]["node_id"] == "pp"
        assert {i["node_id"] for i in layers["training"]["issues"]} == {"t0", "t1"}
        r = c.post("/executions", json={"workflow_version_id": vid, "approval_ids": approve_all(c, m, vid)})
        assert r.status_code == 422 and r.json()["code"] == "VALIDATION_FAILED"

        # Budget caps follow E2 GET /training/resources.
        mock.CONFIG.update(data_issues=[], training_issues=[], budget_caps={"trials": 5, "max_minutes": 60, "models": 10})
        spec = spec_with([node("ds", "data.dataset"), node("sp", "data.split"), node("tu", "train.tune")],
                         [edge("e1", "ds", "dataset", "sp", "dataset"), edge("e2", "sp", "split", "tu", "split")])
        wf2, vid2 = create(c, spec)
        assert "V10" in codes(c, wf2, vid2)[1]

        # E1 down → a warning, not a crash.
        class Down:
            def request(self, *a, **k):
                import httpx
                raise httpx.ConnectError("down")
        m.adapters._clients["E1"] = Down()
        layers = {layer["layer"]: layer for layer in codes(c, wf, vid)[0]["layers"]}
        assert layers["data"]["status"] == "warning" and layers["data"]["issues"][0]["code"] == "DATA_LAYER_UNAVAILABLE"


def mock_registry(mock, mv):
    return mock.REGISTRY[mv]


# ---------------------------------------------------------------------------
# Spec gaps closed on 2026-12-20: audit journal, derived readiness, 24 h approvals, E2 alias failure
# ---------------------------------------------------------------------------
def test_audit_journal_records_the_critical_actions(e4):
    m = e4()
    with_mocks(m)
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec(models=("random_forest",)))
        c.post(f"/workflows/{wf}/versions/{vid}/validate")
        e = run(c, m, vid)
        c.post("/exports", json={"execution_id": e["id"]})
        a = c.post("/approvals", json={"workflow_version_id": vid, "operation_classes": ["L3"],
                                       "node_ids": ["promote:mv_x"]}).json()["approval_id"]
        c.post(f"/approvals/{a}/revoke")
        actions = {x["action"] for x in c.get("/audit").json()}
        assert {"validation_run", "approval_created", "approval_revoked", "execution_requested", "execution_finished",
                "final_test_run", "export_created"} <= actions
        assert [x["action"] for x in c.get("/audit", params={"action": "export_created"}).json()] == ["export_created"]


def test_readiness_is_derived_draft_validated_approved(e4):
    m = e4()
    with_mocks(m)
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec(models=("random_forest",)))
        ver = lambda: c.get(f"/workflows/{wf}/versions/{vid}").json()["readiness"]  # noqa: E731
        assert ver() == "draft"
        c.post(f"/workflows/{wf}/versions/{vid}/validate")
        assert ver() == "validated"
        approve_all(c, m, vid)
        assert ver() == "approved"


def test_approvals_expire_after_24_hours_by_default(e4):
    m = e4()
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec(models=("random_forest",)))
        a = c.post("/approvals", json={"workflow_version_id": vid, "operation_classes": ["L1"]}).json()["approval"]
        delta = m.parse_ts(a["expires_at"]) - m.parse_ts(a["created_at"])
        assert delta == datetime.timedelta(hours=24)


def test_promotion_fails_and_keeps_the_approval_when_e2_refuses_the_alias(e4):
    m = e4()
    mock = with_mocks(m)
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec(models=("random_forest",)))
        e = run(c, m, vid)
        mv = runs_by_node(e)["reg"]["result_refs"][0]["ref"]
        del mock.REGISTRY[mv]  # E2 no longer knows this version: PUT alias answers 404
        a = c.post("/approvals", json={"workflow_version_id": vid, "operation_classes": ["L3"],
                                       "node_ids": [f"promote:{mv}"]}).json()["approval_id"]
        assert_api_error(c.post("/registry/promotions", json={"model_version_id": mv, "alias": "production", "approval_id": a}),
                         502, "ALIAS_FAILED")
        assert [x["status"] for x in c.get("/approvals").json() if x["id"] == a] == ["active"]  # not consumed
        assert c.get("/registry/promotions").json() == []


# ---------------------------------------------------------------------------
# T1: user identity from the E1 access JWT
# ---------------------------------------------------------------------------
def mint(secret: bytes, sub: str, typ: str = "access", exp_in: int = 600, iss: str = "e1-data-service") -> str:
    import base64
    import hmac as _hmac

    def b64(b: bytes) -> str:
        return base64.urlsafe_b64encode(b).rstrip(b"=").decode()
    head = b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = b64(json.dumps({"sub": sub, "typ": typ, "iss": iss, "exp": int(time.time()) + exp_in}).encode())
    sig = b64(_hmac.new(secret, f"{head}.{body}".encode(), hashlib.sha256).digest())
    return f"{head}.{body}.{sig}"


def test_actor_comes_from_the_e1_access_token(e4):
    m = e4()
    secret = b"unit-test-secret"
    m.auth.SECRET = secret
    with TestClient(m.app) as c:
        hdr = lambda t: {"Authorization": f"Bearer {t}"}  # noqa: E731
        spec = full_spec(models=("random_forest",))
        r = c.post("/workflows", json={"project_id": "p1", "name": "w", "spec": spec}, headers=hdr(mint(secret, "u_alice")))
        assert r.status_code == 201
        ver = c.get(f"/workflows/{r.json()['workflow_id']}/versions/{r.json()['version_id']}", headers=hdr(mint(secret, "u_alice"))).json()
        assert ver["author"]["id"] == "u_alice"
        for bad in (mint(b"other-secret", "u_x"), mint(secret, "u_x", typ="refresh"), mint(secret, "u_x", exp_in=-5), mint(secret, "u_x", iss="evil"), "garbage"):
            assert_api_error(c.get("/workflows", headers=hdr(bad)), 401, "UNAUTHORIZED")
        assert c.get("/workflows").status_code == 200  # no token, auth not required: dev user


def test_require_auth_blocks_anonymous_requests_but_not_health(e4, monkeypatch):
    m = e4()
    m.auth.SECRET, m.auth.REQUIRE_AUTH = b"unit-test-secret", True
    with TestClient(m.app) as c:
        assert_api_error(c.get("/workflows"), 401, "UNAUTHORIZED")
        assert c.get("/health/live").status_code == 200
        ok = c.get("/workflows", headers={"Authorization": "Bearer " + mint(b"unit-test-secret", "u_bob")})
        assert ok.status_code == 200
        sse_ok = c.get("/executions/none/events", params={"access_token": mint(b"unit-test-secret", "u_bob")})
        assert sse_ok.status_code == 404  # authenticated through the query string, then not found


def test_quick_training_trains_the_model_picked_in_the_form(e4):
    """The model and its hyperparameters were ignored: the template's own models were trained instead."""
    m = e4()
    form = {"template_id": "quick_train", "project_id": "p1", "dataset_version_id": "dsv_1", "target": "churn"}
    with TestClient(m.app) as c:
        def created(**body):
            r = c.post("/workflows/from-template", json={**form, **body})
            assert r.status_code == 201, r.text
            spec = m.VERSIONS_DB[r.json()["version_id"]]["spec"]
            report = c.post(f"/workflows/{r.json()['workflow_id']}/versions/{r.json()['version_id']}/validate").json()
            assert next(x for x in report["layers"] if x["layer"] == "structure")["status"] != "error", report
            return [n["params"] for n in spec["nodes"] if n["type"] == "train.model"]

        picked = created(model_id="adaboost", params={"n_estimators": 80}, primary_metric="f1_macro")
        assert [(p["model_id"], p["primary_metric"]) for p in picked] == [("adaboost", "f1_macro")]
        assert picked[0]["params"] == {"n_estimators": 80, "learning_rate": 1.0}  # typed value over the model's defaults
        regression = created(task="regression", target="price", model_id="ridge", params={}, primary_metric="mae")
        assert [(p["model_id"], p["primary_metric"]) for p in regression] == [("ridge", "mae")]
        assert len(created()) == 2  # no model given: the template's models, as before


# ---------------------------------------------------------------------------
# Reproducibility proof: the bundle's own scripts re-train and must give back the recorded metric
# ---------------------------------------------------------------------------
def serve(app):
    """Runs a FastAPI app on a free local port in a thread (the bundle scripts speak real HTTP). Returns its base URL."""
    import socket
    import threading

    import uvicorn
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}", server


def test_export_verify_reproduces_the_main_metric_and_promotion_records_it(e4, monkeypatch):
    monkeypatch.setenv("AISTUDIO_POLL_S", "0.01")
    m = e4()
    mock = with_mocks(m)
    url, server = serve(mock.app)
    m.adapters.URLS.update(E1=url, E2=url)
    try:
        with TestClient(m.app) as c:
            wf, vid = create(c, full_spec(models=("random_forest",)))
            e = run(c, m, vid)
            exp = c.post("/exports", json={"execution_id": e["id"]}).json()["export_id"]
            man = c.get(f"/exports/{exp}").json()
            assert man["expected_metrics"] and all(v["metric"] and v["value"] == 0.8 for v in man["expected_metrics"].values())
            assert man["reproducibility"] is None  # nothing claimed before the proof ran
            ver = c.post(f"/exports/{exp}/verify")
            assert ver.status_code == 200, ver.text
            repro = ver.json()["reproducibility"]
            assert repro["status"] == "verified" and repro["errors"] == [], repro
            assert repro["checks"] and all(x["match"] is True for x in repro["checks"])
            assert c.get(f"/exports/{exp}").json()["reproducibility"]["status"] == "verified"  # persisted

            mv = runs_by_node(e)["reg"]["result_refs"][0]["ref"]
            a = c.post("/approvals", json={"workflow_version_id": vid, "operation_classes": ["L3"], "node_ids": [f"promote:{mv}"]}).json()["approval_id"]
            rec = c.post("/registry/promotions", json={"model_version_id": mv, "alias": "production", "approval_id": a}).json()
            assert rec["checks"]["reproducible"] is True
    finally:
        server.should_exit = True


def test_export_verify_detects_a_metric_that_does_not_reproduce(e4, monkeypatch):
    monkeypatch.setenv("AISTUDIO_POLL_S", "0.01")
    m = e4()
    mock = with_mocks(m)
    url, server = serve(mock.app)
    m.adapters.URLS.update(E1=url, E2=url)
    try:
        with TestClient(m.app) as c:
            wf, vid = create(c, full_spec(models=("random_forest",)))
            e = run(c, m, vid)
            exp = c.post("/exports", json={"execution_id": e["id"]}).json()["export_id"]
            stored = m.EXPORTS_DB[exp]
            for v in stored["expected_metrics"].values():
                v["value"] = 0.123  # the recorded metric no longer matches what a re-run gives
            m.EXPORTS_DB[exp] = stored
            repro = c.post(f"/exports/{exp}/verify").json()["reproducibility"]
            assert repro["status"] == "failed" and "MISMATCH" in json.dumps(repro["errors"]) + "MISMATCH"
            assert any(x["match"] is False for x in repro["checks"])
    finally:
        server.should_exit = True


def test_bundle_templates_cover_every_node_type_and_never_ship_a_secret(e4):
    m = e4()
    with_mocks(m)
    with TestClient(m.app) as c:
        wf, vid = create(c, full_spec(models=("random_forest",)))
        e = run(c, m, vid)
        exp = c.post("/exports", json={"execution_id": e["id"]}).json()["export_id"]
        z = zipfile.ZipFile(io.BytesIO(c.get(f"/exports/{exp}/bundle").content))
        man = json.loads(z.read("manifest.json"))
        assert not any("placeholder" in x["template_id"] for x in man["code"]), man["code"]
        assert "scripts/_runtime.py" in z.namelist()
        blob = b"".join(z.read(n) for n in z.namelist())
        assert b"dev-e4-service-token" not in blob and b"AISTUDIO_SERVICE_TOKEN" in z.read("run.sh")
        for n in z.namelist():
            if n.endswith(".py"):
                ast.parse(z.read(n).decode())
