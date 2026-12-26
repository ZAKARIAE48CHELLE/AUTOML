"""Metric names must match their values (live Expliquer answers of 2026-12-26 on the merged build)."""
from app.agent import Agent
from app.llm import FakeLLM
from app.metric_check import labeled, mislabeled
from app.tools import ToolContext, build_registry
from app.tools.read_tools import run_view
from test_run_facts import LR_4027, LR_D3EA

TEST_D3EA = {**LR_D3EA, "test_metrics": {"accuracy": 0.9167, "balanced_accuracy": 0.75, "precision": 0.9242,
                                         "recall": 0.9167, "f1": 0.9048, "f1_macro": 0.8095}}


def test_each_score_carries_its_french_label():
    assert labeled({"balanced_accuracy": 0.75, "precision": 0.9242}) == {
        "balanced_accuracy (Exactitude équilibrée)": 0.75, "precision (Précision)": 0.9242}
    assert run_view(TEST_D3EA)["test_metrics"]["recall (Rappel)"] == 0.9167


def test_live_mislabels_are_caught_with_the_right_name():
    exec_answer = ("il obtient des scores parfaits (**1.0**) en validation croisée mais chute significativement à **0.75** "
                   "pour la précision (`balanced_accuracy`) et **0.8095** pour le rappel (`recall`) sur le test final.")
    assert mislabeled(exec_answer, [run_view(TEST_D3EA)]) == [
        "0.75 n'est pas Précision (precision) : c'est Exactitude équilibrée (balanced_accuracy)",
        "0.8095 n'est pas Rappel (recall) : c'est F1 (Macro) (f1_macro)"]
    run_answer = "Les métriques montrent un score global de 0,8526 (F1), mais une précision de 0,9 et surtout une **balanced_accuracy de 0,5**"
    assert mislabeled(run_answer, [run_view(LR_4027)]) == ["0,9 n'est pas Précision (precision) : c'est Exactitude (accuracy)"]


def test_right_names_pass():
    ok = ("Le meilleur run est **run_ca04a450** avec un score de **0.8095** sur le jeu de test (métrique principale : `f1_macro`). "
          "Chute à **0.75** en `balanced_accuracy` et une exactitude équilibrée de 0.75 ; f1_macro qui passe de 1.0 à 0.8095, "
          "rappel 0.9167, précision : 0,9242.")
    assert mislabeled(ok, [run_view(TEST_D3EA)]) == []


def test_agent_asks_for_a_fix_then_falls_back_rather_than_show_a_wrong_name():
    import fakes
    clients, *_ = fakes.make_clients()
    ctx = ToolContext(project_id=fakes.PROJECT, mode="guided", clients=clients)
    wrong = {"action": "answer", "answer": "Le run run_rf_01 a une précision de 0.842."}   # 0.842 is its accuracy
    r = Agent(FakeLLM([{"action": "call_tool", "tool": "get_experiment", "args": {"run_id": "run_rf_01"}}, wrong,
                       {"action": "answer", "answer": "Le run run_rf_01 a une exactitude de 0.842."}]), build_registry()).run("Explique", ctx)
    assert r.answer == "Le run run_rf_01 a une exactitude de 0.842." and not r.fallback_used
    r = Agent(FakeLLM([{"action": "call_tool", "tool": "get_experiment", "args": {"run_id": "run_rf_01"}}, wrong, wrong, wrong]),
              build_registry()).run("Explique", ctx)
    assert r.fallback_used and "précision de 0.842" not in r.answer and r.mislabeled_metrics
