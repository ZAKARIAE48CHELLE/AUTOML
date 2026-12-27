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
    assert main.CONVERSATION_STATE[r.json()["conversation_id"]]["dataset_version_id"] == DSV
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


def test_chat_history_is_scoped_per_user_and_resumable(api):
    """Two users on the same project keep separate, DB-backed histories (not the old shared in-memory list)."""
    c, llm, _ = api
    llm.push({"action": "answer", "answer": "Bonjour Alice."})
    c.post("/assistant/messages", json={"project_id": PROJECT, "message": "Salut", "user_email": "alice@x.com"})
    llm.push({"action": "answer", "answer": "Bonjour Bob."})
    c.post("/assistant/messages", json={"project_id": PROJECT, "message": "Coucou", "user_email": "bob@x.com"})

    alice_history = c.get("/assistant/messages", params={"project_id": PROJECT, "user_email": "alice@x.com"}).json()
    bob_history = c.get("/assistant/messages", params={"project_id": PROJECT, "user_email": "bob@x.com"}).json()

    assert [m["text"] for m in alice_history] == ["Salut", "Bonjour Alice."]
    assert [m["text"] for m in bob_history] == ["Coucou", "Bonjour Bob."]


def test_conversations_can_be_fetched_by_email(api):
    c, llm, _ = api
    llm.push({"action": "answer", "answer": "Projet A."})
    c.post("/assistant/messages", json={"project_id": "p_a", "message": "Hello A", "user_email": "carol@x.com"})
    llm.push({"action": "answer", "answer": "Projet B."})
    c.post("/assistant/messages", json={"project_id": "p_b", "message": "Hello B", "user_email": "carol@x.com"})

    convs = c.get("/assistant/conversations", params={"user_email": "carol@x.com"}).json()
    assert [cv["project_id"] for cv in convs] == ["p_b", "p_a"]   # most recent first
    assert convs[0]["message_count"] == 2 and convs[0]["last_message"]["text"] == "Projet B."
    assert c.get("/assistant/conversations", params={"user_email": "nobody@x.com"}).json() == []

    one = c.get(f"/assistant/conversations/{convs[1]['id']}", params={"user_email": "carol@x.com"}).json()
    assert [m["text"] for m in one["messages"]] == ["Hello A", "Projet A."]
    # another user cannot read it
    assert c.get(f"/assistant/conversations/{convs[1]['id']}", params={"user_email": "eve@x.com"}).status_code == 404


def test_a_user_can_hold_several_conversations_in_one_project(api):
    c, llm, _ = api
    who = {"project_id": "p_multi", "user_email": "dan@x.com"}
    llm.push({"action": "answer", "answer": "Réponse A."})
    first = c.post("/assistant/messages", json={**who, "message": "Bonjour"}).json()
    llm.push({"action": "answer", "answer": "Réponse B."})
    second = c.post("/assistant/messages", json={**who, "message": "Autre sujet", "new_conversation": True}).json()
    assert first["conversation_id"] != second["conversation_id"]

    # continuing the first one explicitly does not touch the second
    llm.push({"action": "answer", "answer": "Suite A."})
    again = c.post("/assistant/messages", json={**who, "message": "Merci",
                                                "conversation_id": first["conversation_id"]}).json()
    assert again["conversation_id"] == first["conversation_id"]

    convs = c.get("/assistant/conversations", params=who).json()
    assert [cv["id"] for cv in convs] == [first["conversation_id"], second["conversation_id"]]  # latest activity first
    assert [cv["title"] for cv in convs] == ["Bonjour", "Autre sujet"]           # titled by first message
    msgs = lambda cid: [m["text"] for m in c.get("/assistant/messages", params={**who, "conversation_id": cid}).json()]
    assert msgs(first["conversation_id"]) == ["Bonjour", "Réponse A.", "Merci", "Suite A."]
    assert msgs(second["conversation_id"]) == ["Autre sujet", "Réponse B."]
    # without conversation_id: the most recently active one
    assert [m["text"] for m in c.get("/assistant/messages", params=who).json()][-1] == "Suite A."

    # another user cannot post into it, and deletion removes it
    r = c.post("/assistant/messages", json={"project_id": "p_multi", "user_email": "eve@x.com", "message": "x",
                                            "conversation_id": first["conversation_id"]})
    assert r.status_code == 404
    assert c.delete(f"/assistant/conversations/{second['conversation_id']}", params={"user_email": "dan@x.com"}).status_code == 204
    assert [cv["id"] for cv in c.get("/assistant/conversations", params=who).json()] == [first["conversation_id"]]


def test_a_stopped_turn_returns_409_and_saves_nothing(api):
    c, llm, main = api
    who = {"project_id": "p_stop", "user_email": "stop@x.com"}
    c.post("/assistant/turns/t_stop_1/cancel")
    llm.push({"action": "answer", "answer": "Jamais affiché."})
    r = c.post("/assistant/messages", json={**who, "message": "Bonjour", "client_turn_id": "t_stop_1"})
    assert r.status_code == 409 and r.json()["code"] == "LLM_CANCELLED"
    assert c.get("/assistant/conversations", params=who).json() == []    # no empty conversation left behind
    assert "t_stop_1" not in main.CANCELLED_TURNS


def test_stop_between_steps_skips_the_pending_tool_call(api):
    """Stop pressed while the model was choosing a tool: the tool (here an edit) must not run."""
    from app.llm import LLMCancelled
    from fakes import DSV
    c, llm, main = api
    polls = []
    llm.push({"action": "call_tool", "tool": "create_workflow", "args": {"task": "classification", "target": "churn"}})
    ctx = main.ToolContext(project_id=PROJECT, mode="guided", clients=main.CLIENTS, dataset_version_id=DSV)
    with pytest.raises(LLMCancelled):
        main.AGENT.run("Crée un workflow", ctx, should_stop=lambda: polls.append(1) or len(polls) > 1)
    assert ctx.workflow_id is None   # create_workflow never ran


def test_explanation_is_written_by_the_agent_from_the_real_run(api):
    c, llm, _ = api
    llm.push({"action": "call_tool", "tool": "get_experiment", "args": {"run_id": "run_rf_01"}},
             {"action": "answer", "answer": "Le random forest atteint un F1 de 0.821 et une accuracy de 0.842."})
    r = c.post("/assistant/explanations", json={"subject_ref": "run:run_rf_01", "project_id": PROJECT})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["simulated"] is False and "0.821" in body["text"]
    assert any(e["source_type"] == "run" and e["source_id"] == "run_rf_01" for e in body["evidence_refs"])
    actions = [a["action"] for a in c.get("/assistant/audit", params={"project_id": PROJECT}).json()]
    assert "assistant_explanation" in actions


def test_explanation_cannot_read_another_projects_run(api):
    c, llm, _ = api
    llm.push({"action": "call_tool", "tool": "get_experiment", "args": {"run_id": "run_secret"}},
             {"action": "answer", "answer": "Ce run n'appartient pas au projet."})
    body = c.post("/assistant/explanations", json={"subject_ref": "run:run_secret", "project_id": PROJECT}).json()
    assert body["evidence_refs"] == [] and "knn" not in body["text"]


def test_explanation_rejects_unknown_subjects(api):
    c, _, _ = api
    assert c.post("/assistant/explanations", json={"subject_ref": "dataset:x", "project_id": PROJECT}).status_code == 422


def test_conversations_can_be_renamed_and_searched(api):
    c, llm, _ = api
    who = {"project_id": "p_search", "user_email": "erin@x.com"}
    llm.push({"action": "answer", "answer": "Les valeurs manquantes sont faibles."})
    a = c.post("/assistant/messages", json={**who, "message": "Bonjour"}).json()["conversation_id"]
    llm.push({"action": "answer", "answer": "Je prépare le plan."})
    b = c.post("/assistant/messages", json={**who, "message": "Un plan avec 100% de rappel", "new_conversation": True}).json()["conversation_id"]

    r = c.put(f"/assistant/conversations/{a}/title", params={"user_email": "erin@x.com"}, json={"title": "  Qualité   des données "})
    assert r.status_code == 200 and r.json()["title"] == "Qualité des données"
    assert c.put(f"/assistant/conversations/{a}/title", params={"user_email": "erin@x.com"}, json={"title": "   "}).status_code == 422
    assert c.put(f"/assistant/conversations/{a}/title", params={"user_email": "eve@x.com"}, json={"title": "x"}).status_code == 404

    search = lambda q: [cv["id"] for cv in c.get("/assistant/conversations", params={**who, "q": q}).json()]
    assert search("QUALITÉ") == [a] and search("qualite") == [a]   # title, case- and accent-insensitive
    assert search("manquantes") == [a]       # message content
    assert search("100%") == [b]             # % is literal, not a wildcard
    assert search("%") == [b]
    assert search("introuvable") == []
    assert set(search("")) == {a, b}


def test_explanation_runs_read_only_in_every_mode(api, monkeypatch):
    import app.main as main
    from app.agent import TurnResult
    c, _, _ = api
    seen = []
    monkeypatch.setattr(main.AGENT, "run", lambda q, ctx, **kw: seen.append(ctx) or TurnResult(turn_id="t", answer="ok", grounded=True))
    c.post("/assistant/explanations", json={"subject_ref": "run:run_rf_01", "project_id": PROJECT})
    assert seen and seen[0].read_only
