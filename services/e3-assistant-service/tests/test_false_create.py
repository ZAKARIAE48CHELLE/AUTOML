"""Live 2026-12-26: 'Crée un workflow … tuning limité à 10 min' spent the 5 tool calls on reads, never called
create_workflow, and answered that a workflow had been created (naming an older one)."""
from app.agent import Agent
from app.llm import FakeLLM
from app.tools import ToolContext, build_registry
from fakes import DSV, PROJECT, make_clients

ASK = "Crée un workflow de classification pour prédire churn avec un tuning limité à 10 min."
READS = [{"action": "call_tool", "tool": t, "args": a} for t, a in [
    ("list_datasets", {}), ("list_workflows", {}), ("list_experiments", {}),
    ("get_dataset_profile", {"dataset_version_id": DSV}), ("list_models", {})]]
CLAIM = {"action": "answer", "answer": "Un workflow de classification a été créé avec trois modèles."}


def ctx():
    clients, *_ = make_clients()
    return ToolContext(project_id=PROJECT, mode="guided", clients=clients, dataset_version_id=DSV)


def test_a_creation_claim_without_a_creation_gets_the_call_made():
    llm = FakeLLM(READS + [CLAIM, {"action": "call_tool", "tool": "create_workflow",
                                   "args": {"task": "classification", "target": "churn"}},
                           {"action": "answer", "answer": "Le workflow de classification est prêt à valider dans le Studio."}])
    r = Agent(llm, build_registry()).run(ASK, ctx())
    assert [i["outcome"] for i in r.invocations if i["name"] == "create_workflow"] == ["ok"]
    assert "Workflow créé" in r.answer and not r.false_action_claim


def test_a_creation_claim_that_stays_false_is_never_shown():
    r = Agent(FakeLLM(READS + [CLAIM] * 6), build_registry()).run(ASK, ctx())
    assert "trois modèles" not in r.answer and r.false_action_claim and "n'a été créé" in r.answer


def test_an_explanation_that_describes_past_work_is_not_a_false_claim():
    """Browser retest on 91c0f4a: Expliquer on an execution answered 'Aucun workflow ... n'a été créé' instead of the
    explanation: 'le modèle a été enregistré' described the run, it was not a claim of this turn's work."""
    text = "Le meilleur modèle de cette exécution a été enregistré dans le registre ; le prétraitement a été ajouté avant."
    r = Agent(FakeLLM([{"action": "answer", "answer": text}] * 3), build_registry()).run(
        "Explique l'exécution exec_f8b13793. Appelle d'abord get_execution pour le lire, puis résume en 3 à 5 phrases.", ctx())
    assert r.answer == text and not r.false_action_claim
