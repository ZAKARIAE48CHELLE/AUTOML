"""E3 HTTP API with the agent wired in (scripted LLM, in-memory E1/E2/E4)."""
import pytest
from fastapi.testclient import TestClient

from app.llm import FakeLLM
from fakes import DSV, PROJECT, make_clients


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    import app.main as main
    clients, *_ = make_clients()
    llm = FakeLLM()
    monkeypatch.setattr(main, "CLIENTS", clients)
    monkeypatch.setattr(main, "LLM", llm)
    monkeypatch.setattr(main.AGENT, "llm", llm)
    main.CONVERSATION_STATE.clear()
    with TestClient(main.app) as c:
        yield c, llm, main


def test_tools_and_llm_status_are_exposed(api):
    c, _, _ = api
    tools = {t["name"]: t for t in c.get("/assistant/tools").json()}
    assert tools["create_workflow"]["operation_class"] == "L1" and tools["create_workflow"]["mutates"]
    assert tools["get_dataset_profile"]["owner"] == "E1"
    assert c.get("/assistant/llm/status").json()["status"] == "ready"
    assert c.get("/health/ready").json()["llm_provider"]["provider"] == "fake"


def test_chat_runs_the_agent_and_keeps_the_contract_shape(api):
    c, llm, main = api
    llm.push({"action": "call_tool", "tool": "get_dataset_profile", "args": {"dataset_version_id": DSV}},
             {"action": "answer", "answer": "Le dataset compte 200 lignes."})
    r = c.post("/assistant/messages", json={"project_id": PROJECT, "message": "Combien de lignes ?", "context_refs": [DSV]})
    assert r.status_code == 200, r.text
    reply = r.json()["reply"]
    assert reply["role"] == "assistant" and reply["text"] == "Le dataset compte 200 lignes." and reply["simulated"] is False
    assert any(e["source_type"] == "profile" for e in reply["evidence_refs"])
    assert main.CONVERSATION_STATE[PROJECT]["dataset_version_id"] == DSV
    history = c.get("/assistant/messages", params={"project_id": PROJECT}).json()
    assert [m["role"] for m in history[-2:]] == ["user", "assistant"]
    actions = [a["action"] for a in c.get("/assistant/audit", params={"project_id": PROJECT}).json()]
    assert "assistant_turn" in actions


def test_workflow_creation_in_chat_offers_open_workflow(api):
    c, llm, _ = api
    llm.push({"action": "call_tool", "tool": "create_workflow", "args": {"task": "classification", "target": "churn"}},
             {"action": "answer", "answer": "Brouillon créé."})
    reply = c.post("/assistant/messages", json={"project_id": PROJECT, "message": "Crée un workflow pour prédire churn",
                                                "context_refs": [DSV]}).json()["reply"]
    assert reply["proposed_actions"][0]["kind"] == "open_workflow" and reply["proposed_actions"][0]["ref"].startswith("wf_")


def test_unavailable_model_is_an_explicit_503(api):
    c, llm, _ = api
    llm.available = False
    r = c.post("/assistant/messages", json={"project_id": PROJECT, "message": "Bonjour"})
    assert r.status_code == 503
    body = r.json()
    assert body["code"] == "LLM_UNAVAILABLE" and body["details"]["provider"] == "fake" and body["request_id"]
