"""Browser retest on 91c0f4a: in chat, 'Je veux un bon modèle' asked nothing and described a dataset of 10 000 rows,
50 variables and 3 classes that does not exist. The goal form asked the right question."""
from app.agent import Agent
from app.llm import FakeLLM
from app.tools import ToolContext, build_registry, dispatch
from fakes import PROJECT, make_clients


def ctx():
    clients, *_ = make_clients()
    return ToolContext(project_id=PROJECT, mode="guided", clients=clients)


def test_a_vague_goal_in_chat_gets_the_goal_question():
    invent = {"action": "call_tool", "tool": "recommend_models", "args": {"task_type": "classification", "n_rows": 10000}}
    llm = FakeLLM([invent, {"action": "answer", "answer": "Pour 10000 lignes, prenez random_forest."}])
    r = Agent(llm, build_registry()).run("Je veux un bon modèle", ctx())
    assert "prédire une colonne" in r.answer and "10000" not in r.answer and not r.invocations


def test_a_goal_with_a_task_is_not_stopped():
    llm = FakeLLM([{"action": "answer", "answer": "Je regarde vos données pour prédire churn."}])
    r = Agent(llm, build_registry()).run("Je veux un bon modèle pour prédire churn", ctx())
    assert r.answer.startswith("Je regarde")


def test_recommend_models_keeps_no_dataset_size_nobody_gave():
    c = ctx()
    c.user_text = c.user_message = "Quels modèles pour de la classification ?"
    inv = dispatch(build_registry(), "recommend_models", {"task_type": "classification", "n_rows": 10000, "n_features": 50,
                                                          "n_classes": 3}, c)
    assert inv["outcome"] == "ok" and (inv["data"]["n_rows"], inv["data"]["n_features"], inv["data"]["n_classes"]) == (None, None, None)
