"""Several statistical-test prompts in a row keep their context (columns, results) through the chat API."""
import pytest
from fastapi.testclient import TestClient

from app.llm import FakeLLM
from fakes import DSV, PROJECT, make_clients

WHO = {"project_id": PROJECT, "user_email": "stats@emsi.ma", "context_refs": [DSV]}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    import app.main as main
    clients, e1, _, _ = make_clients()
    llm = FakeLLM()
    monkeypatch.setattr(main, "CLIENTS", clients)
    monkeypatch.setattr(main, "LLM", llm)
    monkeypatch.setattr(main.AGENT, "llm", llm)
    main.CONVERSATION_STATE.clear()
    with TestClient(main.app) as c:
        yield c, llm, e1


def stat(test_id, **cols):
    return {"action": "call_tool", "tool": "run_statistical_test", "args": {"test_id": test_id, **cols}}


def answer(text):
    return {"action": "answer", "answer": text}


def test_four_stat_prompts_in_a_row_keep_columns_and_results(api):
    c, llm, e1 = api
    turns = [
        ("Fais un test ANOVA de tenure_months selon contract et interprète-le.",
         [stat("anova", value="tenure_months", group="contract"), answer("ANOVA : F = 42.5, p = 0.0001, on rejette H0.")]),
        # follow-up without columns, and the model forgets them: they come from the earlier message
        ("Et avec un test de Kruskal-Wallis ?",
         [stat("kruskal"), answer("Kruskal-Wallis : statistique 2.71, p = 0.2581, on ne rejette pas H0.")]),
        ("Est-ce que churn dépend de contract ? Fais un khi-deux.",
         [stat("chi2", x="churn", y="contract"), answer("Khi-deux : statistique 7.42, p = 0.0245, on rejette H0.")]),
        # no tool: compares results of the three earlier turns
        ("Compare les trois p-values.",
         [answer("ANOVA p = 0.0001 et khi-deux p = 0.0245 rejettent H0 ; Kruskal-Wallis p = 0.2581 ne la rejette pas.")]),
    ]
    conv = None
    for prompt, script in turns:
        llm.push(*script)
        body = {**WHO, "message": prompt, **({"conversation_id": conv} if conv else {"new_conversation": True})}
        r = c.post("/assistant/messages", json=body)
        assert r.status_code == 200, r.text
        conv = r.json()["conversation_id"]
        assert r.json()["reply"]["text"] == script[-1]["answer"]   # shown as written: no fallback, no repair

    kruskal = e1.stat_bodies[1]   # the model gave no columns: the ones named in the ANOVA prompt are reused
    assert (kruskal["value"], kruskal["group"]) == ("tenure_months", "contract")
    last_prompt = llm.requests[-1].messages
    carried = "\n".join(m["content"] for m in last_prompt if m["role"] == "assistant")
    assert "p = 0.2581" in carried and "Faits vérifiés" in carried   # earlier tool facts reach the model
    assert sum(1 for m in last_prompt if m["role"] == "user") >= 4    # all four prompts are in the window
