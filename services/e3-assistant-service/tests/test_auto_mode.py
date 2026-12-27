"""WP09 Auto mode: portfolio → run (E4 only, approvals from packages/policy) → tuning of the best, bounded by budgets."""
import itertools

import pytest

from app import audit
from app.agent import Agent
from app.config import AgentLimits
from app.database import SessionLocal
from app.models import AuditEventModel
from app.llm import FakeLLM
from app.policy import policy
from app.tools import ToolContext, build_registry, dispatch
from fakes import DSV, PROJECT, make_clients

_turns = itertools.count()


@pytest.fixture
def env():
    clients, _, _, e4 = make_clients()
    e4.mode = "auto"
    with SessionLocal() as db:   # fresh run budget per test: the audit is persisted across tests
        db.query(AuditEventModel).filter(AuditEventModel.project_id == PROJECT,
                                         AuditEventModel.action == "execution_requested").delete()
        db.commit()
    ctx = ToolContext(project_id=PROJECT, mode="auto", clients=clients, dataset_version_id=DSV,
                      turn_id=f"turn_auto{next(_turns)}", user_text="Trouve le meilleur modèle pour prédire churn")
    reg = build_registry()
    return reg, ctx, e4, None


def new_turn(ctx):
    ctx.turn_id = f"turn_auto{next(_turns)}"


def approve_plan(e4, version_id, budget):
    """The user's one click in Auto mode: an L2 plan approval with a budget (lineage scope)."""
    import httpx
    r = httpx.Client(base_url="http://e4", transport=httpx.MockTransport(e4)).post(
        "/approvals", json={"workflow_version_id": version_id, "operation_classes": ["L2"], "budget": budget})
    assert r.status_code == 201, r.text
    return r.json()


def plan(env):
    reg, ctx, e4, _ = env
    inv = dispatch(reg, "propose_auto_plan", {"task": "classification", "target": "churn"}, ctx)
    assert inv["outcome"] == "ok", inv
    return inv


def run_count(ctx, outcome="ok"):
    return len(audit.events(ctx.project_id, action="execution_requested", request_id=ctx.turn_id, outcome=outcome))


def test_portfolio_of_three_compatible_models_and_its_plan_budget(env):
    _, _, e4, _ = env
    inv = plan(env)
    d = inv["data"]
    spec = e4.versions[d["version_id"]]["spec"]
    models = [n["params"]["model_id"] for n in spec["nodes"] if n["type"] == "train.model"]
    assert models == d["auto_plan"]["portfolio"] and len(models) == policy.AUTO_PORTFOLIO_SIZE == 3
    assert [n["type"] for n in spec["nodes"]].count("eval.compare") == 1
    assert not any(n["type"] in ("eval.final_test", "model.register", "train.tune") for n in spec["nodes"])
    assert d["auto_plan"]["plan_budget"] == {"trials": 20, "max_minutes": 10, "models": 4}
    assert d["validation"]["valid"] and e4.executions == {}          # a draft: nothing ran


@pytest.mark.parametrize("mode", ["guided", "expert"])
def test_request_execution_is_refused_outside_auto_mode(env, mode):
    reg, ctx, e4, _ = env
    wf = plan(env)["data"]["workflow_id"]
    ctx.mode = mode
    inv = dispatch(reg, "request_execution", {"workflow_id": wf}, ctx)
    assert inv["outcome"] == "refused" and inv["error"]["code"] == "POLICY_REFUSED" and "Auto" in inv["error"]["message"]
    assert "POST /executions" not in e4.calls


def test_without_the_users_plan_approval_e4_runs_nothing(env):
    reg, ctx, e4, _ = env
    wf = plan(env)["data"]["workflow_id"]
    inv = dispatch(reg, "request_execution", {"workflow_id": wf}, ctx)
    assert inv["outcome"] == "ok" and inv["data"]["status"] == "approval_required"
    assert inv["data"]["missing"] == [{"operation_class": "L2", "kind": "plan", "node_ids": inv["data"]["missing"][0]["node_ids"]}]
    assert e4.executions == {} and "POST /executions" in e4.calls      # E4 decided, not E3
    assert run_count(ctx, "refused") == 1 and run_count(ctx) == 0


def test_full_auto_loop_portfolio_then_tuning_of_the_best_within_one_plan_approval(env):
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    approve_plan(e4, d["version_id"], d["auto_plan"]["plan_budget"])

    first = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"]}, ctx)
    assert first["outcome"] == "ok" and first["data"]["status"] == "succeeded", first
    exec_id = first["data"]["execution_id"]
    assert first["refs"]["execution_id"] == exec_id and run_count(ctx) == 1
    again = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"]}, ctx)   # same turn: cap of 1
    assert again["outcome"] == "refused" and "par tour" in again["error"]["message"] and len(e4.executions) == 1

    new_turn(ctx)
    tuned = dispatch(reg, "derive_tuning_version", {"execution_id": exec_id}, ctx)
    assert tuned["outcome"] == "ok", tuned
    t = tuned["data"]
    spec = e4.versions[t["version_id"]]["spec"]
    tune = [n for n in spec["nodes"] if n["type"] == "train.tune"]
    best_node = e4.executions[exec_id]["node_runs"][-2]["node_id"]          # fake leaderboard: last model wins
    winner = next(n for n in spec["nodes"] if n["id"] == best_node)
    assert len(tune) == 1 and tune[0]["params"]["model_id"] == winner["params"]["model_id"] == t["tuned_model"]
    assert tune[0]["params"]["budget"] == policy.AUTO_TUNE_BUDGET
    assert e4.versions[t["version_id"]]["parent_version_id"] == d["version_id"]
    assert any(e["from"]["node"] == tune[0]["id"] and e["to"]["port"] == "runs" for e in spec["edges"])
    assert t["budget_needed"] == d["auto_plan"]["plan_budget"] and t["reuse_from_execution_id"] == exec_id

    second = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"], "reuse_from_execution_id": exec_id}, ctx)
    assert second["data"]["status"] == "succeeded"                         # lineage plan approval covers the tuning
    assert e4.executions[second["data"]["execution_id"]]["reuse_from"] == exec_id


def test_a_derived_version_above_the_approved_budget_waits_for_the_user(env):
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    approve_plan(e4, d["version_id"], {"trials": 5, "max_minutes": 10, "models": 3})   # covers the portfolio only
    exec_id = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"]}, ctx)["data"]["execution_id"]
    new_turn(ctx)
    dispatch(reg, "derive_tuning_version", {"execution_id": exec_id}, ctx)
    inv = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"], "reuse_from_execution_id": exec_id}, ctx)
    assert inv["data"]["status"] == "approval_required" and inv["data"]["missing"][0]["kind"] == "plan"
    assert len(e4.executions) == 1


def test_daily_run_budget(env):
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    approve_plan(e4, d["version_id"], d["auto_plan"]["plan_budget"])
    for i in range(policy.AUTO_RUN_CAPS["per_day"]):
        audit.record(ctx.project_id, "execution_requested", resource_ref=f"exec_old{i}", request_id=f"turn_old{i}")
    inv = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"]}, ctx)
    assert inv["outcome"] == "refused" and "24 h" in inv["error"]["message"]
    assert "POST /executions" not in e4.calls


def test_tuning_needs_a_succeeded_execution_with_a_best_model(env):
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    inv = dispatch(reg, "derive_tuning_version", {"workflow_id": d["workflow_id"]}, ctx)
    assert inv["outcome"] == "invalid_args" and "Aucune exécution" in inv["error"]["message"]


def test_agent_never_claims_a_run_that_e4_refused(env):
    reg, ctx, e4, _ = env
    wf = plan(env)["data"]["workflow_id"]
    new_turn(ctx)
    claim = {"action": "answer", "answer": "J'ai lancé l'exécution du plan."}
    llm = FakeLLM([{"action": "call_tool", "tool": "request_execution", "args": {"workflow_id": wf}}]
                  + [claim] * (AgentLimits().max_repairs + 1))
    res = Agent(llm, reg, AgentLimits()).run("Lance le plan", ctx)
    assert res.false_action_claim and res.fallback_used and "Aucune exécution n'a été lancée" in res.answer
    assert e4.executions == {}
    honest = {"action": "answer", "answer": "Rien n'a été lancé : approuvez d'abord le plan dans le Studio."}
    res = Agent(FakeLLM([{"action": "call_tool", "tool": "request_execution", "args": {"workflow_id": wf}}, honest]),
                reg, AgentLimits()).run("Lance le plan", ctx)
    assert not res.fallback_used and res.answer == honest["answer"]


def test_system_prompt_explains_request_execution_only_in_auto(env):
    reg, ctx, _, _ = env
    agent = Agent(FakeLLM([]), reg, AgentLimits())
    assert "request_execution" in agent.system_prompt(ctx) and "propose_auto_plan" in agent.system_prompt(ctx)
    ctx.mode = "guided"
    assert "n'existe qu'en mode Auto" in agent.system_prompt(ctx)


def test_only_metrics_the_training_node_accepts_are_offered(env):
    # regression (live check): a metric outside train.model's enum was offered → E4 refused the plan
    reg, ctx, e4, _ = env
    for tool in ("propose_auto_plan", "create_workflow"):
        inv = dispatch(reg, tool, {"task": "classification", "target": "churn", "primary_metric": "not_a_metric"}, ctx)
        assert inv["outcome"] == "invalid_args"
    enum = reg.get("propose_auto_plan").args_schema()["properties"]["primary_metric"]["anyOf"][0]["enum"]
    assert {"f1", "f1_macro", "roc_auc"} <= set(enum) and "not_a_metric" not in enum
    assert e4.workflows == {}


# ---------------------------------------------------------------- Dec 19 live retest: "Améliore le meilleur modèle."
def test_improve_the_best_model_reuses_the_existing_target_and_keeps_the_best_model(env, monkeypatch):
    import fakes
    reg, ctx, e4, _ = env
    first = plan(env)                                   # the project already has a workflow built with target churn
    monkeypatch.setattr(fakes, "RUNS", [{**fakes.RUNS[0], "model_id": "knn", "metrics": {"f1": 0.95}},
                                        {**fakes.RUNS[0], "id": "run_lr", "model_id": "logistic_regression", "metrics": {"f1": 0.5}}])
    new_turn(ctx)
    ctx.user_text = ctx.user_message = "Améliore le meilleur modèle."   # no target in what the user wrote
    inv = dispatch(reg, "propose_auto_plan", {"task": "classification"}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    d = inv["data"]
    assert d["target"] == "churn" and d["auto_plan"]["portfolio"][0] == "knn" and d["best_run"]["model_id"] == "knn"
    assert d["workflow_id"] != first["data"]["workflow_id"]


def test_auto_mode_sends_improve_requests_from_create_workflow_to_the_auto_plan(env):
    reg, ctx, _, _ = env
    ctx.user_text = ctx.user_message = "Améliore le meilleur modèle."
    inv = dispatch(reg, "create_workflow", {"task": "classification", "target": "churn"}, ctx)
    assert inv["outcome"] == "invalid_args" and "propose_auto_plan" in inv["error"]["message"]


def test_improve_request_that_only_announces_a_plan_is_made_to_call_it(env, monkeypatch):
    """Live 2026-12-26: 'Améliore le meilleur modèle.' got 'je vais créer un plan…' and no plan."""
    import fakes
    reg, ctx, e4, _ = env
    plan(env)
    monkeypatch.setattr(fakes, "RUNS", [{**fakes.RUNS[0], "model_id": "knn", "metrics": {"f1": 0.95}}])
    new_turn(ctx)
    llm = FakeLLM([{"action": "call_tool", "tool": "list_experiments", "args": {}},
                   {"action": "answer", "answer": "Je vais créer un plan AutoML pour améliorer knn."},
                   {"action": "call_tool", "tool": "propose_auto_plan", "args": {"task": "classification"}},
                   {"action": "answer", "answer": "Plan proposé : 3 modèles, à approuver dans le Studio."}])
    r = Agent(llm, reg).run("Améliore le meilleur modèle.", ctx)
    assert [i["name"] for i in r.invocations] == ["list_experiments", "propose_auto_plan"]
    assert r.invocations[-1]["outcome"] == "ok" and r.answer.startswith("Plan proposé")



def test_improve_request_still_plans_after_reads_used_the_budget(env, monkeypatch):
    """Live check 2026-12-26: five reads used the tool budget, so the plan was never made and the turn fell back."""
    import fakes
    reg, ctx, e4, _ = env
    plan(env)
    monkeypatch.setattr(fakes, "RUNS", [{**fakes.RUNS[0], "model_id": "knn", "metrics": {"f1": 0.95}}])
    new_turn(ctx)
    reads = [{"action": "call_tool", "tool": t, "args": a} for t, a in [
        ("list_experiments", {}), ("list_workflows", {}), ("list_datasets", {}),
        ("recommend_models", {"task_type": "classification"}), ("list_models", {})]]
    llm = FakeLLM(reads + [{"action": "call_tool", "tool": "get_experiment", "args": {"run_id": "run_x"}},   # live: one more read
                           {"action": "answer", "answer": "Je vais créer un plan AutoML pour améliorer knn."},
                           {"action": "call_tool", "tool": "propose_auto_plan", "args": {"task": "classification"}},
                           {"action": "answer", "answer": "Plan proposé : 3 modèles, à approuver dans le Studio."}])
    r = Agent(llm, reg).run("Améliore mon modèle, son score f1 est trop faible.", ctx)
    assert r.invocations[-1]["name"] == "propose_auto_plan" and r.invocations[-1]["outcome"] == "ok"
    assert r.answer.startswith("Plan proposé")
    capped = [m["content"] for m in llm.requests[-1].messages if m["content"].startswith("Plafond")]
    assert capped and "propose_auto_plan" in capped[0]   # the cap points to the plan, not to "answer now"

def test_best_run_never_compares_runs_of_another_dataset_or_metric(env, monkeypatch):
    """Browser test: best_run() picked a 0.99 of another dataset over the user's latest work."""
    import fakes
    from app.tools.auto_tools import best_run
    _, ctx, _, _ = env
    other = {**fakes.RUNS[0], "id": "run_other", "split_id": "split_A", "primary_metric": "f1", "metrics": {"f1": 0.99},
             "created_at": "2026-12-26T10:00:00"}
    mine = {**fakes.RUNS[0], "id": "run_mine", "split_id": "split_B", "primary_metric": "f1_macro", "metrics": {"f1_macro": 0.6},
            "created_at": "2026-12-26T12:00:00"}
    monkeypatch.setattr(fakes, "RUNS", [other, mine])
    ctx.workflow_id = None
    assert best_run(ctx)["id"] == "run_mine"
    ctx.user_text = "Améliore run_other"                     # a run the user names wins
    assert best_run(ctx)["id"] == "run_other"


def test_best_run_of_the_project_for_a_named_target_skips_runs_of_other_targets(env, monkeypatch):
    """Browser retest on 91c0f4a: "Quel est le meilleur run du projet pour prédire churn ?" named an anomaly model
    trained on another file, because list_experiments ranked every run of the project together."""
    import fakes
    reg, ctx, e4, _ = env
    d = plan(env)["data"]                                    # target churn
    approve_plan(e4, d["version_id"], d["auto_plan"]["plan_budget"])
    exec_id = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"]}, ctx)["data"]["execution_id"]
    churn = {**fakes.RUNS[0], "id": "run_churn", "execution_id": exec_id, "split_id": "s1", "primary_metric": "f1",
             "metrics": {"f1": 0.7}, "created_at": "2026-12-26T10:00:00"}
    other = {**fakes.RUNS[0], "id": "run_anomaly", "execution_id": "exec_elsewhere", "split_id": "s2", "primary_metric": "f1",
             "metrics": {"f1": 0.99}, "created_at": "2026-12-26T11:00:00"}
    monkeypatch.setattr(fakes, "RUNS", [churn, other])
    new_turn(ctx)
    ctx.user_text = "Quel est le meilleur run du projet pour prédire churn ?"
    inv = dispatch(reg, "list_experiments", {}, ctx)
    out = inv["data"]
    assert out["best_run_id"] == "run_churn" and out["target"] == "churn"
    # recheck on 996085f: the fallback list put the anomaly run first and never named the best one
    assert [e["source_id"] for e in inv["evidence"]] == ["run_churn"] and "Meilleur run" in inv["evidence"][0]["summary"]
    # ...and ~18 s per turn went to E4 calls: a second call reads no workflow or execution again
    n = len(e4.calls)
    dispatch(reg, "list_experiments", {}, ctx)
    assert not [c for c in e4.calls[n:] if "/workflows" in c or "/executions" in c]


def test_derive_without_ids_tunes_the_users_run_not_the_latest_draft(env, monkeypatch):
    """Browser test: derive_tuning_version read the latest workflow (a fresh draft) and said 'Aucune exécution terminée'."""
    import fakes
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    approve_plan(e4, d["version_id"], d["auto_plan"]["plan_budget"])
    exec_id = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"]}, ctx)["data"]["execution_id"]
    best = next(ref["ref"] for nr in e4.executions[exec_id]["node_runs"] for ref in nr.get("result_refs") or [] if ref.get("port") == "best")
    monkeypatch.setattr(fakes, "RUNS", [{**fakes.RUNS[0], "id": best, "execution_id": exec_id, "split_id": "s1",
                                         "metrics": {"f1": 0.7}, "created_at": "2026-12-26T12:00:00"}])
    new_turn(ctx)
    dispatch(reg, "propose_auto_plan", {"task": "classification", "target": "churn"}, ctx)   # a newer draft, never run
    new_turn(ctx)
    ctx.execution_id = None
    inv = dispatch(reg, "derive_tuning_version", {}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    assert inv["data"]["reuse_from_execution_id"] == exec_id and inv["data"]["best_run_id"] == best


def test_a_tuning_version_made_this_turn_is_always_in_the_reply(env):
    """Live recheck 2026-12-26: derive_tuning_version made the version, the turn fell back, the reply never said so."""
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    approve_plan(e4, d["version_id"], d["auto_plan"]["plan_budget"])
    exec_id = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"]}, ctx)["data"]["execution_id"]
    new_turn(ctx)
    bad = {"action": "answer", "answer": "Version wfv_inventee prête."}
    r = Agent(FakeLLM([{"action": "call_tool", "tool": "derive_tuning_version", "args": {"execution_id": exec_id}}] + [bad] * 3),
              reg).run("Améliore mon modèle.", ctx)
    v = r.invocations[0]["data"]
    assert r.fallback_used and v["version_id"] in r.answer and v["change"] in r.answer


def test_improve_keeps_the_inherited_target_when_the_model_fills_it_in(env):
    """Browser retest on 91c0f4a: the model passed the inherited target (or the metric) itself, and the plan asked
    for the target again ("Vous n'avez pas indiqué la cible « f1_macro »")."""
    reg, ctx, e4, _ = env
    plan(env)                                   # the user's workflow: target churn, confirmed when it was built
    new_turn(ctx)
    ctx.user_text = ctx.user_message = "Améliore mon modèle, son score f1_macro est trop faible."
    for given in ({"target": "churn", "dataset_version_id": DSV}, {"target": "f1_macro", "dataset_version_id": DSV},
                  {"target": "valeur_cible", "primary_metric": "accuracy"}, {}):
        inv = dispatch(reg, "propose_auto_plan", {"task": "classification", **given}, ctx)
        assert inv["outcome"] == "ok", (given, inv.get("error"))
        meta = e4.versions[inv["data"]["version_id"]]["spec"]["metadata"]
        assert meta["target"] == "churn" and meta["objective"]["primary_metric"] == "f1_macro"   # the metric the user named
    inv = dispatch(reg, "propose_auto_plan", {"task": "classification", "target": "contract"}, ctx)
    assert inv["outcome"] == "invalid_args" and "contract" in inv["error"]["message"]   # another column: still asked


def test_launch_after_approval_runs_the_approved_version_that_has_not_run(env):
    """Browser retest on 91c0f4a: 'J'ai approuvé le plan, lance l'exécution' launched 0 of 2 times: the model passed
    the version id as workflow_id (404), then built a new workflow whose target was the column named in « le plan »."""
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    approve_plan(e4, d["version_id"], d["auto_plan"]["plan_budget"])
    new_turn(ctx)
    other = dispatch(reg, "propose_auto_plan", {"task": "classification", "target": "churn"}, ctx)["data"]["workflow_id"]
    new_turn(ctx)                                 # ^ a newer draft, not approved
    ctx.user_text = ctx.user_message = "J'ai approuvé le plan, lance l'exécution"
    # live: the version id given as workflow id; an invented version "v1" with another workflow; no id at all
    for args in ({"workflow_id": d["version_id"]}, {"workflow_id": other, "version_id": "v1"}, {}):
        ctx.workflow_id = None
        inv = dispatch(reg, "request_execution", args, ctx)
        assert inv["outcome"] == "ok" and inv["data"].get("execution_id"), (args, inv.get("error"), inv.get("data"))
        assert inv["data"]["version_id"] == d["version_id"]
        if not args:
            break
        new_turn(ctx)
        e4.executions.clear()   # the second form must find it again
    new_turn(ctx)
    again = dispatch(reg, "request_execution", {}, ctx)   # already run: nothing approved is left to launch
    assert again["outcome"] != "ok" or not again["data"].get("execution_id")
    built = dispatch(reg, "create_workflow", {"task": "classification"}, ctx)
    assert built["outcome"] == "invalid_args" and "request_execution" in built["error"]["message"]


def test_a_launch_request_still_launches_after_reads_used_the_budget(env):
    """Browser retest: 'J'ai approuvé le plan, lance l'exécution' ended on a list of facts, with no launch."""
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    approve_plan(e4, d["version_id"], d["auto_plan"]["plan_budget"])
    new_turn(ctx)
    reads = [{"action": "call_tool", "tool": t, "args": a} for t, a in [
        ("list_experiments", {}), ("list_workflows", {}), ("list_datasets", {}),
        ("recommend_models", {"task_type": "classification"}), ("list_models", {})]]
    llm = FakeLLM(reads + [{"action": "call_tool", "tool": "get_workflow", "args": {"workflow_id": d["workflow_id"]}},
                           {"action": "answer", "answer": "Voici les informations du projet."},
                           {"action": "call_tool", "tool": "request_execution", "args": {}},
                           {"action": "answer", "answer": "Exécution acceptée par E4, suivez-la dans le Studio."}])
    r = Agent(llm, reg).run("J'ai approuvé le plan, lance l'exécution", ctx)
    assert r.invocations[-1]["name"] == "request_execution" and r.invocations[-1]["data"].get("execution_id")
    capped = [m["content"] for m in llm.requests[-1].messages if m["content"].startswith("Plafond")]
    assert capped and "request_execution" in capped[0]


def test_an_improve_turn_that_never_calls_the_plan_still_ends_with_one(env):
    """Live, 2 of 5: 'Améliore mon modèle, son score f1_macro est trop faible.' read 5 times, never called the plan
    tool despite the nudges, and ended on a list of facts. The plan is a draft only: the server makes it."""
    reg, ctx, e4, _ = env
    plan(env)                                   # the user's workflow (target churn), never run
    new_turn(ctx)
    facts = {"action": "answer", "answer": "Voici les informations du projet."}
    r = Agent(FakeLLM([facts] * 4), reg).run("Améliore mon modèle, son score f1_macro est trop faible.", ctx)
    made = [i for i in r.invocations if i["name"] in ("derive_tuning_version", "propose_auto_plan") and i["outcome"] == "ok"]
    assert made and made[-1]["data"]["workflow_id"] in r.answer and not e4.executions   # a draft, named, nothing ran


EXPLAIN = "Explique l'exécution exec_x. Appelle d'abord get_execution pour le lire, puis résume en 3 à 5 phrases."


def test_explain_in_auto_with_no_approved_version_explains_and_launches_nothing(env):
    """Browser recheck on 996085f: Expliquer in Auto answered "L'exécution a été refusée…" (tool_refused request_execution)."""
    reg, ctx, e4, _ = env
    d = plan(env)["data"]                                    # a version, never approved
    new_turn(ctx)
    ctx.read_only = True
    llm = FakeLLM([{"action": "call_tool", "tool": "request_execution", "args": {"workflow_id": d["workflow_id"]}},
                   {"action": "answer", "answer": "Le workflow n'a pas encore été exécuté."}])
    r = Agent(llm, reg).run(EXPLAIN, ctx)
    assert not e4.executions and all(i["name"] != "request_execution" or i["outcome"] == "refused" for i in r.invocations)
    assert "- request_execution —" not in llm.requests[0].messages[0]["content"]   # not even offered
    assert not any(i["name"] in ("propose_auto_plan", "derive_tuning_version") for i in r.invocations)
    assert "refusée" not in r.answer


def test_explain_in_auto_with_an_approved_unrun_version_launches_nothing(env):
    """Browser recheck on 996085f: Expliquer in Auto launched exec_0ff1a213 on the approved, not yet run wfv_e576f6e2."""
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    approve_plan(e4, d["version_id"], d["auto_plan"]["plan_budget"])
    new_turn(ctx)
    ctx.read_only = True
    llm = FakeLLM([{"action": "call_tool", "tool": "request_execution", "args": {}},
                   {"action": "answer", "answer": "Le workflow n'a pas encore été exécuté."}])
    Agent(llm, reg).run(EXPLAIN, ctx)
    assert not e4.executions
    ctx.read_only = False                                    # the launch request itself still launches the approved version
    new_turn(ctx)
    inv = dispatch(reg, "request_execution", {}, ctx)
    assert inv["outcome"] == "ok" and inv["data"]["version_id"] == d["version_id"]


def test_derive_with_an_execution_id_given_as_run_id_tunes_that_execution(env, monkeypatch):
    """Browser recheck on 996085f: "Améliore le meilleur modèle" failed with "Run introuvable : exec_a5da635b"."""
    import fakes
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    approve_plan(e4, d["version_id"], d["auto_plan"]["plan_budget"])
    exec_id = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"]}, ctx)["data"]["execution_id"]
    new_turn(ctx)
    ctx.execution_id = None
    inv = dispatch(reg, "derive_tuning_version", {"workflow_id": d["workflow_id"], "run_id": exec_id}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    assert inv["data"]["reuse_from_execution_id"] == exec_id


def test_an_explanation_drops_an_invented_model_suggestion_and_keeps_the_rest(env):
    """Browser recheck on 996085f, exec_bc4c3172: the model kept suggesting a model absent from the catalog, and the
    whole explanation became "decision_tree n'est pas entraînable dans E2 actuellement" plus a bare list."""
    reg, ctx, _, _ = env
    new_turn(ctx)
    ctx.read_only = True
    bad = {"action": "answer", "answer": "Le Random Forest est le meilleur modèle de cette exécution. Essaie Extra Trees pour aller plus loin."}
    r = Agent(FakeLLM([{"action": "call_tool", "tool": "list_models", "args": {"task": "classification"}}] + [bad] * 3), reg).run(EXPLAIN, ctx)
    assert not r.fallback_used, (r.hallucinated_models, [(i["name"], i["outcome"]) for i in r.invocations])
    assert r.answer == "Le Random Forest est le meilleur modèle de cette exécution."


def test_derive_ignores_a_run_the_user_never_named(env, monkeypatch):
    """Browser recheck c098cac (p_c350d775): the model passed the weak run's id from the history, the new plan said
    "meilleur run" for it. Only a run the user names overrides the best one."""
    import fakes
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    approve_plan(e4, d["version_id"], d["auto_plan"]["plan_budget"])
    exec_id = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"]}, ctx)["data"]["execution_id"]
    best = next(ref["ref"] for nr in e4.executions[exec_id]["node_runs"] for ref in nr.get("result_refs") or [] if ref.get("port") == "best")
    base = {**fakes.RUNS[0], "execution_id": exec_id, "split_id": "s1", "created_at": "2026-12-26T12:00:00"}
    monkeypatch.setattr(fakes, "RUNS", [{**base, "id": best, "metrics": {"f1": 0.7}}, {**base, "id": "run_weak01", "metrics": {"f1": 0.3}}])
    new_turn(ctx)
    ctx.execution_id, ctx.user_text = None, "Améliore le meilleur modèle"
    inv = dispatch(reg, "derive_tuning_version", {"workflow_id": d["workflow_id"], "run_id": "run_weak01"}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    assert inv["data"]["best_run_id"] == best


def test_a_fallback_reads_as_sentences_and_leads_with_what_was_built(env):
    """Browser recheck c098cac: 3 of 4 plan answers were a bare list (the turn hit the 40 000-token cap)."""
    from app.config import AgentLimits
    assert AgentLimits().max_tokens_turn >= 80000
    reg, ctx, e4, _ = env
    d = plan(env)["data"]
    approve_plan(e4, d["version_id"], d["auto_plan"]["plan_budget"])
    exec_id = dispatch(reg, "request_execution", {"workflow_id": d["workflow_id"]}, ctx)["data"]["execution_id"]
    new_turn(ctx)
    bad = {"action": "answer", "answer": "Version wfv_inventee prête."}
    r = Agent(FakeLLM([{"action": "call_tool", "tool": "derive_tuning_version", "args": {"execution_id": exec_id}}] + [bad] * 3),
              reg).run("Améliore mon modèle.", ctx)
    v = r.invocations[0]["data"]
    assert r.fallback_used and f"J'ai préparé une nouvelle version (`{v['version_id']}`)" in r.answer
    assert "\n- " not in r.answer and "Voici les informations vérifiées" not in r.answer


def test_an_auto_goal_with_a_tuning_limit_builds_its_draft(env):
    """Live 6589a7c, Auto: "Prédire churn avec churn_retest, tuning limité à 10 min" was refused as "improve the best
    model" (create_workflow BUILD_REFUSED), 5 of 5, and nothing was built. A draft only: nothing runs before approval."""
    reg, ctx, e4, _ = env
    new_turn(ctx)
    r = Agent(FakeLLM([{"action": "call_tool", "tool": "create_workflow", "args": {"task": "classification", "target": "churn"}},
                       {"action": "answer", "answer": "Brouillon créé avec un tuning limité à 10 minutes."}]),
              reg).run("Prédire churn avec churn.csv, tuning limité à 10 min", ctx)
    inv = next(i for i in r.invocations if i["name"] == "create_workflow")
    assert inv["outcome"] == "ok", inv.get("error")
    assert not [i for i in r.invocations if i["name"] == "request_execution"] and e4.executions == {}


def test_an_auto_goal_never_asks_for_a_launch(env):
    """Live b5f631d, Auto: the goal built its draft, then called request_execution 5 of 5 (refused only by the budget,
    which each attempt uses up). Only a message that asks to launch may call it."""
    reg, ctx, e4, _ = env
    new_turn(ctx)
    r = Agent(FakeLLM([{"action": "call_tool", "tool": "create_workflow", "args": {"task": "classification", "target": "churn"}},
                       {"action": "call_tool", "tool": "request_execution", "args": {}},
                       {"action": "answer", "answer": "Brouillon créé, à approuver dans le Studio."}]),
              reg).run("Prédire churn avec churn.csv, tuning limité à 10 min", ctx)
    assert [i["name"] for i in r.invocations] == ["create_workflow"] and e4.executions == {}
