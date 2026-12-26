"""Phase 3 — deterministic workflow construction/editing through E4 (fake E4 with shared-contract validation)."""
import pytest

from app import workflow_builder as wb
from app.tools import ToolContext, build_registry, dispatch
from fakes import DSV, PROJECT, SCHEMA, make_clients


@pytest.fixture
def env():
    clients, e1, e2, e4 = make_clients()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, dataset_version_id=DSV, turn_id="t")
    return build_registry(), ctx, e4


def created(env, **args):
    reg, ctx, e4 = env
    inv = dispatch(reg, "create_workflow", {"task": "classification", "target": "churn", **args}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    return inv


# ---------------------------------------------------------------- builder (pure)
def test_builder_produces_a_structurally_valid_classification_spec():
    spec = wb.build_workflow("classification", DSV, SCHEMA, "churn", "f1", ["random_forest", "gradient_boosting"])
    assert wb.check_structure(spec) == []
    assert [n["type"] for n in spec["nodes"]] == ["data.dataset", "data.split", "data.preprocess", "train.model",
                                                  "train.model", "eval.compare"]
    assert spec["metadata"] == {"task": "classification", "origin": "ai", "target": "churn",
                                "objective": {"primary_metric": "f1", "direction": "maximize"}}
    drop = next(s for s in spec["nodes"][2]["params"]["steps"] if s["type"] == "drop_columns")
    assert drop["columns"] == ["customer_id"]                     # identifier excluded by the shared template
    assert not any(n["type"] in ("eval.final_test", "model.register") for n in spec["nodes"])   # L3 stays manual


@pytest.mark.parametrize("kwargs,msg", [
    ({"target": "nope"}, "absente du dataset"),
    ({"metric": "rmse"}, "non adaptée"),
    ({"models": ["kmeans"]}, "incompatible"),
])
def test_builder_rejects_invalid_requests(kwargs, msg):
    args = {"task": "classification", "dsv_id": DSV, "schema": SCHEMA, "target": "churn", "metric": None, "models": [], **kwargs}
    with pytest.raises(wb.BuildError, match=msg):
        wb.build_workflow(**args)


def test_regression_needs_a_numeric_target():
    with pytest.raises(wb.BuildError, match="ne convient pas"):
        wb.build_workflow("regression", DSV, SCHEMA, "contract", None, [])
    spec = wb.build_workflow("regression", DSV, SCHEMA, "monthly_charges", None, ["ridge"])
    assert spec["metadata"]["objective"]["primary_metric"] == "rmse" and wb.check_structure(spec) == []


def test_structure_check_catches_bad_ports_cycles_and_unconnected_inputs():
    spec = wb.build_workflow("classification", DSV, SCHEMA, "churn", None, ["random_forest"])
    broken = {**spec, "edges": spec["edges"] + [{"id": "eX", "from": {"node": "n5", "port": "board"}, "to": {"node": "n2", "port": "dataset"}}]}
    codes = {i["code"] for i in wb.check_structure(broken)}
    assert "V2" in codes
    cyc = {**spec, "edges": spec["edges"] + [{"id": "eY", "from": {"node": "n4", "port": "run"}, "to": {"node": "n4", "port": "split"}}]}
    assert "V2" in {i["code"] for i in wb.check_structure(cyc)}
    loose = {**spec, "edges": [e for e in spec["edges"] if e["to"]["node"] != "n4"]}
    assert "V3" in {i["code"] for i in wb.check_structure(loose)}


# ---------------------------------------------------------------- tools against E4
def test_create_workflow_saves_in_e4_as_ai_draft_and_validates(env):
    inv = created(env, models=["random_forest", "logistic_regression"], primary_metric="roc_auc")
    _, ctx, e4 = env
    d = inv["data"]
    assert d["validation"]["valid"] and d["validation"]["layers"]["structure"] == "ok"
    v = e4.versions[d["version_id"]]
    assert v["origin"] == "ai" and e4.workflows[d["workflow_id"]]["project_id"] == PROJECT
    assert e4.calls[-2:] == [f"POST /workflows", f"POST /workflows/{d['workflow_id']}/versions/{d['version_id']}/validate"]
    assert not any("/executions" in c or "/approvals" in c for c in e4.calls)       # nothing is executed
    assert inv["refs"] == {"workflow_id": d["workflow_id"], "version_id": d["version_id"]}


def test_add_preprocessing_step_creates_a_child_version(env):
    reg, ctx, e4 = env
    wf = created(env)["data"]
    inv = dispatch(reg, "add_preprocessing_step", {"workflow_id": wf["workflow_id"], "step_type": "minmax_scale",
                                                   "columns": ["tenure_months"]}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    d = inv["data"]
    assert d["parent_version_id"] == wf["version_id"] and d["version_id"] != wf["version_id"]
    steps = next(n for n in e4.versions[d["version_id"]]["spec"]["nodes"] if n["type"] == "data.preprocess")["params"]["steps"]
    assert {"type": "minmax_scale", "columns": ["tenure_months"]} in steps and d["validation"]["valid"]
    assert e4.workflows[wf["workflow_id"]]["latest_version_id"] == d["version_id"]


@pytest.mark.parametrize("args,code_msg", [
    ({"step_type": "standard_scale", "columns": ["contract"]}, "s'applique aux types"),
    ({"step_type": "onehot", "columns": ["churn"]}, "cible"),
    ({"step_type": "onehot", "columns": ["ghost"]}, "absente"),
])
def test_invalid_preprocessing_edits_never_reach_e4(env, args, code_msg):
    reg, ctx, e4 = env
    wf = created(env)["data"]
    before = len(e4.versions)
    inv = dispatch(reg, "add_preprocessing_step", {"workflow_id": wf["workflow_id"], **args}, ctx)
    assert inv["outcome"] == "invalid_args" and inv["error"]["code"] == "BUILD_REFUSED" and code_msg in inv["error"]["message"]
    assert len(e4.versions) == before


def test_add_training_model_wires_split_spec_and_compare(env):
    reg, ctx, e4 = env
    wf = created(env, models=["random_forest"])["data"]
    inv = dispatch(reg, "add_training_model", {"workflow_id": wf["workflow_id"], "model_id": "gradient_boosting"}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    spec = e4.versions[inv["data"]["version_id"]]["spec"]
    new = next(n for n in spec["nodes"] if n["params"].get("model_id") == "gradient_boosting")
    ins = {(e["from"]["node"], e["to"]["port"]) for e in spec["edges"] if e["to"]["node"] == new["id"]}
    assert {p for _, p in ins} == {"split", "spec"} and new["params"]["primary_metric"] == "f1"
    assert any(e["from"]["node"] == new["id"] and e["to"]["port"] == "runs" for e in spec["edges"])
    dup = dispatch(reg, "add_training_model", {"workflow_id": wf["workflow_id"], "model_id": "gradient_boosting"}, ctx)
    assert dup["outcome"] == "invalid_args" and "déjà" in dup["error"]["message"]
    wrong = dispatch(reg, "add_training_model", {"workflow_id": wf["workflow_id"], "model_id": "ridge"}, ctx)
    assert wrong["outcome"] == "invalid_args"                                # regression model in a classification flow


def test_connect_nodes_checks_port_types(env):
    reg, ctx, e4 = env
    wf = created(env, models=["random_forest"])["data"]
    bad = dispatch(reg, "connect_nodes", {"workflow_id": wf["workflow_id"], "from_node": "n1", "from_port": "dataset",
                                          "to_node": "n4", "to_port": "spec"}, ctx)
    assert bad["outcome"] == "invalid_args" and "incompatibles" in bad["error"]["message"]
    full = dispatch(reg, "connect_nodes", {"workflow_id": wf["workflow_id"], "from_node": "n2", "from_port": "split",
                                           "to_node": "n4", "to_port": "split"}, ctx)
    assert full["outcome"] == "invalid_args" and "existe déjà" in full["error"]["message"]
    occupied = dispatch(reg, "connect_nodes", {"workflow_id": wf["workflow_id"], "from_node": "n3", "from_port": "spec",
                                               "to_node": "n4", "to_port": "spec"}, ctx)
    assert occupied["outcome"] == "invalid_args"
    # a valid new link on a multi-input port is accepted and saved as a new version
    before = len(e4.versions)
    spec = e4.versions[wf["version_id"]]["spec"]
    spec["edges"] = [e for e in spec["edges"] if e["to"]["port"] != "runs"]      # simulate an unconnected compare input
    ok = dispatch(reg, "connect_nodes", {"workflow_id": wf["workflow_id"], "from_node": "n4", "from_port": "run",
                                         "to_node": "n5", "to_port": "runs"}, ctx)
    assert ok["outcome"] == "ok", ok.get("error")
    assert len(e4.versions) == before + 1 and ok["data"]["validation"]["valid"]


def test_get_and_validate_workflow(env):
    reg, ctx, _ = env
    wf = created(env)["data"]
    g = dispatch(reg, "get_workflow", {"workflow_id": wf["workflow_id"]}, ctx)
    assert g["outcome"] == "ok" and g["data"]["target"] == "churn" and g["data"]["n_nodes"] == 8
    v = dispatch(reg, "validate_workflow", {"workflow_id": wf["workflow_id"]}, ctx)
    assert v["outcome"] == "ok" and v["data"]["validation"]["valid"]


def test_target_must_be_given_and_named_by_the_user(env):
    reg, ctx, e4 = env
    missing = dispatch(reg, "create_workflow", {"task": "classification"}, ctx)
    assert missing["outcome"] == "invalid_args" and "pose-lui la question" in missing["error"]["message"]
    ctx.user_text = "Prédis quelque chose"
    guessed = dispatch(reg, "create_workflow", {"task": "classification", "target": "churn"}, ctx)
    assert guessed["outcome"] == "invalid_args" and "confirmer" in guessed["error"]["message"]
    ctx.user_text = "Prédis la colonne churn"
    assert dispatch(reg, "create_workflow", {"task": "classification", "target": "churn"}, ctx)["outcome"] == "ok"
    assert len(e4.workflows) == 1
    # the model forgot the target but the user named exactly one compatible column: it is extracted, not guessed
    ctx.user_text = "Crée un workflow sur churn.csv pour prédire churn"
    inv = dispatch(reg, "create_workflow", {"task": "classification"}, ctx)
    assert inv["outcome"] == "ok" and inv["data"]["target"] == "churn"
    ctx.user_text = "Crée un workflow sur churn.csv"                       # file name only: not a target
    assert dispatch(reg, "create_workflow", {"task": "classification"}, ctx)["outcome"] == "invalid_args"


def test_unknown_workflow_id_error_points_to_the_current_workflow(env):
    reg, ctx, _ = env
    wf = created(env)["data"]["workflow_id"]
    ctx.workflow_id = wf
    inv = dispatch(reg, "add_training_model", {"workflow_id": "wf_made_up", "model_id": "knn"}, ctx)
    assert inv["outcome"] == "error" and wf in inv["error"]["message"]


def test_workflow_of_another_project_cannot_be_edited(env):
    reg, ctx, e4 = env
    wf = created(env)["data"]
    e4.workflows[wf["workflow_id"]]["project_id"] = "p_other"
    inv = dispatch(reg, "add_training_model", {"workflow_id": wf["workflow_id"], "model_id": "knn"}, ctx)
    assert inv["outcome"] == "refused" and inv["error"]["code"] == "FORBIDDEN_SCOPE"


# ---------------------------------------------------------------- Dec 19 e2e fixes
def test_created_workflow_ends_with_final_test_then_register(env):
    _, _, e4 = env
    spec = e4.versions[created(env)["data"]["version_id"]]["spec"]
    ids = {n["type"]: n["id"] for n in spec["nodes"]}
    edges = {(e["from"]["node"], e["to"]["node"]) for e in spec["edges"]}
    assert (ids["eval.compare"], ids["eval.final_test"]) in edges and (ids["eval.final_test"], ids["model.register"]) in edges
    assert (ids["eval.compare"], ids["model.register"]) not in edges          # V8: never register straight from compare
    assert wb.check_structure(spec) == []


def test_metric_named_by_the_user_wins_over_the_models_choice(env):
    reg, ctx, e4 = env
    ctx.user_text = ctx.user_message = "Construis un workflow de classification, cible = churn, métrique accuracy"
    inv = dispatch(reg, "create_workflow", {"task": "classification", "target": "churn", "primary_metric": "f1"}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    spec = e4.versions[inv["data"]["version_id"]]["spec"]
    assert {n["params"]["primary_metric"] for n in wb.nodes_of(spec, "train.model")} == {"accuracy"}
    assert spec["metadata"]["objective"]["primary_metric"] == "accuracy"


def test_metric_training_cannot_use_yet_is_refused_not_swapped(env):
    reg, ctx, _ = env
    untrainable = [m for m in wb.contracts.pipeline_type("classification")["metrics"]
                   if m not in wb.trainable_metrics("classification")]
    if not untrainable:
        pytest.skip("the catalog's train.model enum accepts every classification metric")
    ctx.user_text = ctx.user_message = f"workflow de classification, cible churn, métrique {untrainable[0]}"
    inv = dispatch(reg, "create_workflow", {"task": "classification", "target": "churn", "primary_metric": "f1"}, ctx)
    assert inv["outcome"] == "invalid_args" and untrainable[0] in inv["error"]["message"]


@pytest.mark.parametrize("answer,replies,ok", [
    ("oui", ["La seule colonne candidate est churn. Voulez-vous que je l'utilise comme cible ?"], True),
    # live Dec 19: proposed as a statement, then a models question came in between, then "oui"
    ("oui", ["Souhaitez-vous que je crée un brouillon de workflow avec ces modèles ?",
             "Pour ce dataset (`churn_e2e.csv`), la colonne **`churn`** est la seule candidate naturelle pour une cible de "
             "classification, car elle est catégorielle.\n\nLes autres colonnes sont des variables explicatives potentielles : "
             "`age`, `income`, `visits`, `plan`, `city`."], True),
    ("oui", ["Voici le résumé du dataset churn."], False),             # churn named, but never put forward as the target
    ("oui", ["Quelle colonne voulez-vous prédire ?"], False),          # no column proposed
    ("non", ["Voulez-vous utiliser churn comme cible ?"], False),
])
@pytest.mark.parametrize("sent_target", ["churn", None])            # live: the model sent no target at all
def test_short_yes_confirms_only_the_target_the_assistant_proposed(env, answer, replies, ok, sent_target):
    reg, ctx, _ = env
    ctx.user_text, ctx.user_message, ctx.recent_replies = f"Je veux un modèle de classification.\n{answer}", answer, replies
    inv = dispatch(reg, "create_workflow", {"task": "classification", "target": sent_target}, ctx)
    assert (inv["outcome"] == "ok") is ok, inv.get("error")
    if ok:
        assert inv["data"]["target"] == "churn"


def test_live_f1_macro_with_a_final_dot_is_never_silently_swapped(env):
    reg, ctx, e4 = env
    ctx.user_text = ctx.user_message = ("Construis un workflow de classification sur le dataset churn_e2e.csv pour prédire "
                                        "si un client part. Métrique principale : f1_macro.")
    inv = dispatch(reg, "create_workflow", {"task": "classification", "target": "churn", "primary_metric": "f1"}, ctx)
    if "f1_macro" in wb.trainable_metrics("classification"):
        spec = e4.versions[inv["data"]["version_id"]]["spec"]
        assert spec["metadata"]["objective"]["primary_metric"] == "f1_macro"
    else:   # catalog.json's train.model enum (not E3's file) doesn't list it yet: refuse and say so
        assert inv["outcome"] == "invalid_args" and "f1_macro" in inv["error"]["message"]


def test_get_execution_returns_the_trained_runs_scores_and_the_best_run(env, monkeypatch):
    import fakes
    reg, ctx, e4 = env
    d = created(env)["data"]
    spec = e4.versions[d["version_id"]]["spec"]
    trains = [n["id"] for n in wb.nodes_of(spec, "train.model")]
    cmp_ = wb.nodes_of(spec, "eval.compare")[0]["id"]
    e4.executions["exec_t1"] = {"id": "exec_t1", "workflow_id": d["workflow_id"], "workflow_version_id": d["version_id"],
                                "status": "succeeded", "created_at": "2026-12-19T17:00:00",
                                "node_runs": [{"node_id": t, "status": "succeeded", "result_refs": [{"port": "run", "ref": f"run_{t}"}]}
                                              for t in trains]
                                + [{"node_id": cmp_, "status": "succeeded", "result_refs": [{"port": "best", "ref": f"run_{trains[0]}"}]}]}
    monkeypatch.setattr(fakes, "RUNS", fakes.RUNS + [
        {"id": f"run_{t}", "project_id": PROJECT, "model_id": f"m{i}", "primary_metric": "f1", "metrics": {"f1": 0.9 - i / 10},
         "execution_id": "exec_t1"} for i, t in enumerate(trains)])
    g = dispatch(reg, "get_execution", {"execution_id": "exec_t1"}, ctx)
    assert g["outcome"] == "ok", g.get("error")
    assert g["data"]["best_run_id"] == f"run_{trains[0]}"
    assert [(r["run_id"], r["best"]) for r in g["data"]["runs"]] == [(f"run_{t}", i == 0) for i, t in enumerate(trains)]
    assert g["data"]["runs"][0]["validation_metrics"] == {"f1 (F1)": 0.9}
    assert f"run_{trains[0]}" in g["data"]["final_test_note"]           # the final test is for the compared best only



def test_a_requested_tuning_and_its_time_limit_are_built_and_said(env):
    """Browser test 2026-12-26: 'tuning limité à 10 min' gave a plan with no tuning, and the reply did not say so."""
    reg, ctx, e4 = env
    ctx.user_text = ctx.user_message = "Crée un workflow de classification pour prédire churn, avec un tuning limité à 10 min."
    inv = created(env)
    tune = wb.nodes_of(e4.versions[inv["data"]["version_id"]]["spec"], "train.tune")
    assert len(tune) == 1 and tune[0]["params"]["budget"]["max_minutes"] == 10
    assert "tuning de" in inv["data"]["change"] and "10 min max" in inv["data"]["change"]
    ctx.user_text = ctx.user_message = "Prédis churn en classification avec un tuning de 90 minutes."
    inv = created(env)
    assert "60 min max" in inv["data"]["change"] and "90 min demandées" in inv["data"]["change"]
