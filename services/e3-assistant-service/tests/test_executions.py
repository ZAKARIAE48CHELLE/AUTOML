"""Diagnosing a failed execution (user report: the assistant said 'valide, prêt' while the split node had failed)."""
import json

import pytest

from app.agent import Agent
from app.llm import FakeLLM
from app.tools import ToolContext, build_registry, dispatch
from fakes import DSV, PROJECT, make_clients

# Exact node error recorded by E4 for workflow 'zakariae' (exec_03214890): E1 rejected POST /splits.
SPLIT_DIAGNOSTIC = json.dumps({"code": "VALIDATION_ERROR", "message": "Requête invalide.",
                               "details": {"errors": [{"loc": ["body", "split_spec"], "msg": "Field required", "type": "missing"}]},
                               "request_id": "req_2b834b38"})


@pytest.fixture
def env():
    clients, e1, e2, e4 = make_clients()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, dataset_version_id=DSV, turn_id="t")
    reg = build_registry()
    wf = dispatch(reg, "create_workflow", {"task": "classification", "target": "churn", "models": ["random_forest"]}, ctx)["data"]
    ctx.workflow_id = wf["workflow_id"]
    run = lambda nid, st, err=None: {"node_id": nid, "attempt": 1, "status": st, "cached": nid == "n1", "error": err}  # noqa: E731
    skipped = {"code": "UPSTREAM_NOT_SUCCEEDED", "message": "Une entrée amont n'a pas réussi : nœud ignoré.", "diagnostic": ""}
    e4.executions["exec_old"] = {"id": "exec_old", "workflow_id": wf["workflow_id"], "workflow_version_id": wf["version_id"],
                                 "status": "succeeded", "created_at": "2026-11-28T16:00:00Z", "node_runs": []}
    e4.executions["exec_03214890"] = {
        "id": "exec_03214890", "workflow_id": wf["workflow_id"], "workflow_version_id": wf["version_id"], "status": "failed",
        "created_at": "2026-11-28T16:24:15Z", "finished_at": "2026-11-28T16:24:16Z",
        "node_runs": [run("n1", "succeeded"),
                      run("n2", "failed", {"code": "VALIDATION_ERROR", "message": "Requête invalide.", "diagnostic": SPLIT_DIAGNOSTIC}),
                      run("n3", "skipped", skipped), run("n4", "skipped", skipped), run("n5", "skipped", skipped)]}
    return reg, ctx, e4


def test_latest_execution_shows_the_failing_node_cause_and_service(env):
    reg, ctx, _ = env
    inv = dispatch(reg, "get_execution", {}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    d = inv["data"]
    assert d["execution_id"] == "exec_03214890" and d["status"] == "failed"      # latest, not the older success
    assert (d["n_failed"], d["n_skipped"]) == (1, 3)
    f = d["first_failure"]
    assert f["node_id"] == "n2" and f["type"] == "data.split" and f["error_code"] == "VALIDATION_ERROR"
    assert f["cause"] == "body.split_spec : Field required" and f["rejected_by"] == "E1 (POST /splits)"
    skipped = next(n for n in d["nodes"] if n["node_id"] == "n3")
    assert "rejected_by" not in skipped                                           # only the real failure is blamed
    assert any(e["source_id"] == "exec_03214890#n2" for e in inv["evidence"])


def test_execution_on_screen_is_the_default(env):
    reg, ctx, _ = env
    ctx.execution_id = "exec_old"                       # user is on /studio/executions/exec_old
    assert dispatch(reg, "get_execution", {}, ctx)["data"]["execution_id"] == "exec_old"


def test_list_executions_and_explicit_id(env):
    reg, ctx, _ = env
    xs = dispatch(reg, "list_executions", {}, ctx)["data"]
    assert xs["n_executions"] == 2 and xs["executions"][-1]["failed_nodes"] == ["n2"]
    assert dispatch(reg, "get_execution", {"execution_id": "exec_old"}, ctx)["data"]["status"] == "succeeded"


def test_execution_of_another_project_is_refused(env):
    reg, ctx, e4 = env
    e4.workflows[ctx.workflow_id]["project_id"] = "p_other"
    assert dispatch(reg, "get_execution", {"execution_id": "exec_03214890"}, ctx)["outcome"] == "refused"


def test_agent_answers_from_the_execution_not_from_validation(env):
    reg, ctx, _ = env
    llm = FakeLLM([{"action": "call_tool", "tool": "get_execution", "args": {}},
                   {"action": "answer", "answer": "Le nœud Split (n2) a échoué : E1 a refusé POST /splits "
                                                 "(VALIDATION_ERROR, champ split_spec manquant). Les nœuds n3, n4 et n5 ont été ignorés."}])
    r = Agent(llm, reg).run("Quelle est l'erreur dans ce pipeline ?", ctx)
    assert r.grounded and not r.fallback_used and "split_spec" in r.answer
    assert "get_execution" in llm.requests[0].messages[0]["content"]               # rule 6 + tool listed in the prompt
