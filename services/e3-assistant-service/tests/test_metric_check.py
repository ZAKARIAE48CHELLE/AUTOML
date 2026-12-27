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


def test_a_validation_score_called_a_test_score_is_caught():
    """Browser retest on 91c0f4a, exec_b0dcacc6: Random Forest's validation F1 0.8582 given as a test score (it has none)."""
    rf = {"run_id": "run_5bf19e6f", "model_id": "random_forest", "validation_metrics": labeled({"f1": 0.8582, "accuracy": 0.8718}),
          "test_metrics": None}
    ada = {"run_id": "run_efdb4eff", "model_id": "adaboost", "validation_metrics": labeled({"f1": 0.8649, "accuracy": 0.8718}),
           "test_metrics": labeled({"f1": 0.9343, "accuracy": 0.9375})}
    payload = [{"runs": [rf, ada]}]
    assert mislabeled("Random Forest obtient un F1 de 0.8582 sur le jeu de test.", payload) == [
        "0.8582 n'est pas un score de test : c'est un score de validation croisée"]
    ok = ("AdaBoost obtient un F1 de 0.9343 sur le test. Random Forest : F1 de 0.8582 en validation croisée.\n"
          "En validation croisée F1 0.8649 contre 0.9343 sur le test.")
    assert mislabeled(ok, payload) == []


def test_a_sentence_saying_there_is_no_test_score_is_not_a_test_claim():
    """Review finding 1: "Pas de test final, F1 0.8582" is correct and must not be flagged."""
    rf = {"validation_metrics": labeled({"f1": 0.8582}), "test_metrics": None}
    for text in ("Pas de test final, F1 0.8582.", "Aucun test final : F1 0.8582.", "Le test final n'a pas été exécuté, F1 0.8582.",
                 "Random Forest, sans test final, a un F1 de 0.8582.", "No final test was run, F1 0.8582."):
        assert mislabeled(text, [{"runs": [rf]}]) == [], text


WEAK = {"id": "run_182c014e", "model_id": "logistic_regression", "primary_metric": "f1_macro",
        "metrics": {"accuracy": 0.672, "f1_macro": 0.4019, "balanced_accuracy": 0.5}}
TUNED = {"id": "run_4d35cf61", "model_id": "logistic_regression", "primary_metric": "f1_macro",
         "metrics": {"accuracy": 0.7891, "f1_macro": 0.7493, "balanced_accuracy": 0.7612}}
LIVE_COMPARE = ("**Modèle original** (`run_182c014e`) : - **F1 Macro (validation)** : 0.4019 - **Accuracy** : 0.7891\n"
                "**Modèle optimisé** (`run_4d35cf61`) : - **F1 Macro (validation)** : 0.7493 - **Accuracy** : 0.7891")


def test_a_score_of_another_run_is_caught_in_a_comparison():
    # live 2026-12-27, p_73c728b0: only the tuned run was read, its accuracy was given to the weak one too
    assert ("0.7891 n'est pas un score de run_182c014e (c'est celui de run_4d35cf61) : lis ses scores avec get_experiment"
            in mislabeled(LIVE_COMPARE, [run_view(TUNED)]))
    assert mislabeled(LIVE_COMPARE, [run_view(WEAK), run_view(TUNED)]) == [
        "0.7891 n'est pas un score de run_182c014e (c'est celui de run_4d35cf61)"]
    right = LIVE_COMPARE.replace("Accuracy** : 0.7891\n", "Accuracy** : 0.672\n")
    assert mislabeled(right, [run_view(WEAK), run_view(TUNED)]) == []


def test_a_hyperparameter_of_another_run_is_caught():
    """Browser recheck c098cac (p_174c20e3): 2 of 9 comparisons gave the tuned model the weak one's C = 0.001."""
    weak = {**WEAK, "params": {"C": 0.001, "max_iter": 200}}
    tuned = {**TUNED, "params": {"C": 0.4043, "max_iter": 200}}
    answer = "Le modèle original (`run_182c014e`) a C = 0.001. Le modèle optimisé (`run_4d35cf61`) a aussi C = 0.001."
    views = [{**run_view(weak), "params": weak["params"]}, {**run_view(tuned), "params": tuned["params"]}]
    assert mislabeled(answer, views) == ["0.001 n'est pas un score de run_4d35cf61 (c'est celui de run_182c014e)"]


def test_runs_of_an_execution_carry_their_hyperparameters():
    import inspect
    from app.tools import read_tools
    assert '"params": x.get("params")' in inspect.getsource(read_tools.get_execution)
