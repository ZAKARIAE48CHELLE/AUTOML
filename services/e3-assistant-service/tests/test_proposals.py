"""Proposals, governance mode and chat approvals against the in-memory E4 (flags 1-4 and 6 of the E3 review)."""
import httpx
import pytest
from fastapi.testclient import TestClient

from app.clients import ServiceClients
from fakes import DSV, PROJECT, make_clients


@pytest.fixture
def api(monkeypatch):
    import app.main as main
    clients, _, _, e4 = make_clients()
    monkeypatch.setattr(main, "CLIENTS", clients)
    with TestClient(main.app) as c:
        yield c, e4, main
        c.put("/assistant/mode", json={"project_id": PROJECT, "mode": "guided"})


def _goal(c) -> str:
    r = c.post("/assistant/goals/parse", json={"text": "Prédire le churn", "dataset_version_id": DSV})
    return r.json()["goal"]["id"]


def _propose(c, mode: str) -> dict:
    assert c.put("/assistant/mode", json={"project_id": PROJECT, "mode": mode}).status_code == 200
    r = c.post("/assistant/proposals", json={"goal_id": _goal(c), "dataset_version_id": DSV, "project_id": PROJECT})
    assert r.status_code == 200, r.text
    return r.json()


def test_guided_proposal_lists_one_approval_per_costly_step_and_individual_l3(api):
    c, e4, _ = api
    prop = _propose(c, "guided")
    spec = e4.versions[prop["workflow_version_id"]]["spec"]
    l2 = [a for a in prop["required_approvals"] if a["operation_class"] == "L2"]
    l3 = [a for a in prop["required_approvals"] if a["operation_class"] == "L3"]
    assert l2 and all(a["individual"] and len(a["node_ids"]) == 1 for a in l2)
    final = [n["id"] for n in spec["nodes"] if n["type"] == "eval.final_test"]
    assert final and [a["node_ids"][0] for a in l3] == final and all(a["individual"] for a in l3)


def test_auto_mode_asks_one_plan_approval_and_expert_only_l3(api):
    c, _, _ = api
    auto = _propose(c, "auto")["required_approvals"]
    assert [a["individual"] for a in auto if a["operation_class"] == "L2"] == [False]
    expert = _propose(c, "expert")["required_approvals"]
    assert {a["operation_class"] for a in expert} == {"L3"}


def test_mode_and_proposal_are_read_back_from_the_database(api):
    c, _, main = api
    from app.database import SessionLocal
    prop = _propose(c, "auto")
    with SessionLocal() as db:   # what a restarted E3 would read
        assert main.project_mode(db, PROJECT) == "auto"
        assert db.get(main.PlanProposalRecord, prop["id"]).payload_json["workflow_id"] == prop["workflow_id"]
    assert c.get("/assistant/mode", params={"project_id": PROJECT}).json()["mode"] == "auto"
    assert c.get(f"/assistant/proposals/{prop['id']}").json() == prop


def test_proposal_without_e4_is_an_error_not_fake_ids(api, monkeypatch):
    c, _, main = api

    def unreachable(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    down = httpx.Client(base_url="http://e4", transport=httpx.MockTransport(unreachable))
    monkeypatch.setattr(main, "CLIENTS", ServiceClients(E4=down))
    r = c.post("/assistant/proposals", json={"goal_id": _goal(c), "dataset_version_id": DSV, "project_id": PROJECT})
    assert r.status_code == 503 and r.json()["code"] == "SERVICE_UNREACHABLE"
    assert "wf_churn_01" not in r.text


def test_chat_approval_is_forwarded_as_chat_confirm_and_l3_is_refused(api):
    c, e4, _ = api
    prop = _propose(c, "guided")
    step = next(a for a in prop["required_approvals"] if a["operation_class"] == "L2")
    r = c.post("/assistant/approvals", json={"project_id": PROJECT, "workflow_version_id": prop["workflow_version_id"],
                                             "operation_classes": ["L2"], "node_ids": step["node_ids"]})
    assert r.status_code == 201, r.text
    assert e4.approvals[-1]["method"] == "chat_confirm" and e4.approvals[-1]["node_ids"] == step["node_ids"]
    l3 = next(a for a in prop["required_approvals"] if a["operation_class"] == "L3")
    r = c.post("/assistant/approvals", json={"project_id": PROJECT, "workflow_version_id": prop["workflow_version_id"],
                                             "operation_classes": ["L3"], "node_ids": l3["node_ids"]})
    assert r.status_code == 403 and r.json()["code"] == "L3_REQUIRES_CLICK"


def test_versions_edited_by_the_assistant_are_marked_ai(api):
    c, e4, main = api
    prop = _propose(c, "guided")
    spec = e4.versions[prop["workflow_version_id"]]["spec"]
    out = main.CLIENTS.create_version(prop["workflow_id"], prop["workflow_version_id"], spec, "edit")
    assert e4.versions[out["version_id"]]["origin"] == "ai"


def test_a_vague_goal_is_answered_with_questions_and_no_plan(api):
    """Browser test 2026-12-26: 'Je veux un bon modèle' picked clustering, and Générer le plan made a workflow with no target."""
    c, e4, _ = api
    r = c.post("/assistant/goals/parse", json={"text": "Je veux un bon modèle", "dataset_version_id": DSV}).json()
    assert any("prédire une colonne" in q and "clustering" in q for q in r["questions"])
    before = len(e4.workflows)
    p = c.post("/assistant/proposals", json={"goal_id": r["goal"]["id"], "dataset_version_id": DSV, "project_id": PROJECT})
    assert p.status_code == 422 and p.json()["code"] == "GOAL_INCOMPLETE" and len(e4.workflows) == before


def test_a_goal_that_asks_for_tuning_gets_a_tuning_node_with_its_limit(api):
    """Browser retest on 91c0f4a: 'Prédire churn avec run2_churn, tuning limité à 10 min' in the goal form gave a plan
    with no tuning node (the chat built one)."""
    c, e4, _ = api
    g = c.post("/assistant/goals/parse", json={"text": "Prédire le churn, avec un tuning limité à 10 min",
                                                "dataset_version_id": DSV}).json()["goal"]["id"]
    r = c.post("/assistant/proposals", json={"goal_id": g, "dataset_version_id": DSV, "project_id": PROJECT})
    assert r.status_code == 200, r.text
    tune = [n for n in e4.versions[r.json()["workflow_version_id"]]["spec"]["nodes"] if n["type"] == "train.tune"]
    assert len(tune) == 1 and tune[0]["params"]["budget"]["max_minutes"] == 10
    assert any("10 min" in a for a in r.json()["assumptions"])
