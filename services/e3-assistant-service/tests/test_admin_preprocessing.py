"""Preprocessing tools (E1), knowledge docs and admin-catalog tools (tests, components, models)."""
import pytest

from app import admin_catalog
from app.contracts import contracts
from app.tools import ToolContext, build_registry, dispatch
from fakes import DSV, PROJECT, make_clients

CODE = "def run(inputs, params):\n    return {'out': inputs.get('dataset')}\n"


@pytest.fixture
def env():
    admin_catalog.reset()
    clients, e1, e2, e4 = make_clients()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, dataset_version_id=DSV, turn_id="t",
                      user_text="Crée un composant qui normalise une colonne et ajoute-le au workflow")
    yield build_registry(), ctx, e1, e4, clients.fake_admin
    admin_catalog.reset()


def workflow(reg, ctx):
    inv = dispatch(reg, "create_workflow", {"task": "classification", "target": "churn"},
                   ToolContext(**{**ctx.__dict__, "user_text": "prédire churn"}))
    assert inv["outcome"] == "ok", inv.get("error")
    ctx.workflow_id = inv["data"]["workflow_id"]
    return inv["data"]


# ---------------------------------------------------------------- knowledge + preprocessing
def test_read_knowledge_returns_the_doc_written_from_the_code(env):
    reg, ctx, *_ = env
    inv = dispatch(reg, "read_knowledge", {"topic": "preprocessing"}, ctx)
    assert inv["outcome"] == "ok"
    text = inv["data"]["content"]
    assert "onehot" in text and "PP_TARGET_TRANSFORMED" in text and "Limite actuelle" in text


def test_recommend_validate_save_preview(env):
    reg, ctx, e1, *_ = env
    rec = dispatch(reg, "recommend_preprocessing", {"task": "classification", "target": "churn"}, ctx)
    assert rec["outcome"] == "ok" and rec["data"]["rule_ids"] == ["R-ID-01", "R-IMP-01", "R-ENC-01"]
    steps = rec["data"]["steps"]
    val = dispatch(reg, "validate_preprocessing", {"steps": steps, "target": "churn"}, ctx)
    assert val["data"]["status"] == "ok"
    bad = dispatch(reg, "validate_preprocessing", {"steps": [{"type": "onehot", "columns": ["tenure_months"]}]}, ctx)
    assert bad["data"]["status"] == "error" and bad["data"]["issues"][0]["code"] == "PP_DTYPE_MISMATCH"
    saved = dispatch(reg, "save_preprocessing_spec", {"steps": steps}, ctx)
    assert saved["outcome"] == "ok" and saved["refs"] == {"spec_id": "prep_1"}
    prev = dispatch(reg, "preview_preprocessing", {"spec_id": "prep_1"}, ctx)
    assert prev["data"]["missing_after"] == [] and prev["data"]["columns_before"] == 5


def test_step_type_is_a_closed_enum(env):
    reg, ctx, *_ = env
    inv = dispatch(reg, "validate_preprocessing", {"steps": [{"type": "rm_rf", "columns": []}]}, ctx)
    assert inv["outcome"] == "invalid_args"


def test_add_preprocessing_step_accepts_catalog_params_only(env):
    reg, ctx, e1, e4, _ = env
    wf = workflow(reg, ctx)
    ok = dispatch(reg, "add_preprocessing_step", {"step_type": "onehot", "columns": ["contract"],
                                                  "params": {"max_categories": 5}}, ctx)
    assert ok["outcome"] == "ok", ok.get("error")
    steps = next(n for n in e4.versions[ok["data"]["version_id"]]["spec"]["nodes"] if n["type"] == "data.preprocess")["params"]["steps"]
    assert next(s for s in steps if s["type"] == "onehot")["params"] == {"max_categories": 5}
    bad = dispatch(reg, "add_preprocessing_step", {"step_type": "onehot", "columns": ["contract"], "params": {"evil": 1}}, ctx)
    assert bad["outcome"] == "invalid_args" and "evil" in bad["error"]["message"]
    assert wf["workflow_id"] == ok["data"]["workflow_id"]


# ---------------------------------------------------------------- admin catalog
def test_list_and_get_declarations(env):
    reg, ctx, *_ = env
    inv = dispatch(reg, "list_admin_declarations", {}, ctx)
    assert inv["outcome"] == "ok" and inv["data"]["declarations"]["tests"][0]["id"] == "anova_test"
    one = dispatch(reg, "get_admin_declaration", {"kind": "tests", "id": "anova_test"}, ctx)
    assert one["data"]["formula"] == "F = MSB / MSW"
    missing = dispatch(reg, "get_admin_declaration", {"kind": "models", "id": "nope"}, ctx)
    assert missing["outcome"] == "error" and missing["error"]["code"] == "NOT_FOUND"


def test_run_declared_statistical_test_passes_the_declared_name_to_e1(env):
    reg, ctx, e1, *_ = env
    inv = dispatch(reg, "run_statistical_test", {"test_id": "anova_test", "value": "tenure_months", "group": "contract"}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    assert e1.stat_bodies[-1] == {"value": "tenure_months", "group": "contract", "test_name": "ANOVA à un facteur"}
    d = inv["data"]
    assert d["p_value"] == 0.0001 and d["reject_h0"] and d["declared_test"]["formula"] == "F = MSB / MSW"
    assert inv["evidence"][0]["source_type"] == "dataset"
    nope = dispatch(reg, "run_statistical_test", {"test_id": "nope", "value": "tenure_months"}, ctx)
    assert nope["outcome"] == "error" and nope["error"]["code"] == "STAT_NOT_IMPLEMENTED"


def test_create_component_tests_it_then_adds_it_to_the_workflow(env):
    reg, ctx, e1, e4, admin = env
    workflow(reg, ctx)
    inv = dispatch(reg, "create_component", {
        "id": "normalize_col", "label": "Normaliser une colonne", "input_ports": [{"name": "dataset", "type": "Dataset"}],
        "output_ports": [{"name": "out", "type": "Dataset"}], "params": [{"name": "column", "type": "string", "default": "x"}],
        "code": CODE, "test_inputs": {"dataset": [1, 2]}}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    writes = [c for c in admin.calls if not c.startswith("GET")]
    assert writes[:2] == ["POST /admin/components", "POST /admin/components/normalize_col/test"]
    assert "assistant" in admin.docs["components"]["normalize_col"]["description"]
    assert "custom.normalize_col" in contracts.NODE_TYPE_BY_ID
    node = dispatch(reg, "add_custom_node", {"component_id": "normalize_col", "params": {"column": "tenure_months"}}, ctx)
    assert node["outcome"] == "ok", node.get("error")
    spec = e4.versions[node["data"]["version_id"]]["spec"]
    assert inv["data"]["added_to_workflow"]["workflow_id"] == ctx.workflow_id   # current workflow: added at creation
    n = [n for n in spec["nodes"] if n["type"] == "custom.normalize_col"][-1]
    assert n["params"] == {"column": "tenure_months"}
    assert any(e["to"] == {"node": n["id"], "port": "dataset"} for e in spec["edges"])


def test_failed_sandbox_test_deletes_the_component(env):
    reg, ctx, _, _, admin = env
    inv = dispatch(reg, "create_component", {"id": "broken", "label": "Cassé", "output_ports": [{"name": "out", "type": "Dataset"}],
                                             "code": "def run(inputs, params):\n    raise ValueError('boom')\n"}, ctx)
    assert inv["outcome"] == "invalid_args" and "boom" in inv["error"]["message"]
    assert "broken" not in admin.docs["components"] and admin.calls[-1] == "DELETE /admin/components/broken"


def test_shared_catalog_writes_need_an_explicit_request(env):
    reg, ctx, _, _, admin = env
    ctx.user_text = "Quels composants existent ?"
    inv = dispatch(reg, "create_component", {"id": "sneaky", "label": "x", "output_ports": [{"name": "out", "type": "Dataset"}],
                                             "code": CODE}, ctx)
    assert inv["outcome"] == "refused" and not admin.docs["components"]
    m = dispatch(reg, "create_model", {"id": "my_xgb", "label": "XGB", "task": ["classification"]}, ctx)
    assert m["outcome"] == "refused" and not admin.docs["models"]


def test_create_model_declares_it_and_adds_a_training_node_flagged_untrainable(env):
    reg, ctx, e1, e4, admin = env
    workflow(reg, ctx)
    ctx.user_text = "Crée un nouveau modèle XGBoost et mets-le dans le workflow"
    inv = dispatch(reg, "create_model", {"id": "my_xgb", "label": "XGBoost maison", "task": ["classification"],
                                         "dependencies": ["xgboost>=2.0"]}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    d = inv["data"]
    assert d["created"] and d["trainable_by_e2"] is False and "xgboost>=2.0" in d["dependencies"]
    spec = e4.versions[d["workflow"]["version_id"]]["spec"]
    assert any(n["type"] == "train.model" and n["params"]["model_id"] == "my_xgb" for n in spec["nodes"])
    again = dispatch(reg, "create_model", {"id": "random_forest", "label": "RF", "task": ["classification"]}, ctx)
    assert again["outcome"] == "invalid_args"


def test_component_code_must_define_run_inputs_params(env):
    reg, ctx, _, _, admin = env
    inv = dispatch(reg, "create_component", {"id": "bad_sig", "label": "x", "output_ports": [{"name": "out", "type": "Dataset"}],
                                             "code": "def on_run(context, dataset):\n    return {}"}, ctx)
    assert inv["outcome"] == "invalid_args" and "def run(inputs, params)" in inv["error"]["message"]
    assert not [c for c in admin.calls if not c.startswith("GET")]


def test_create_component_with_a_workflow_adds_the_node_in_the_same_call(env):
    reg, ctx, _, e4, _ = env
    wf = workflow(reg, ctx)
    inv = dispatch(reg, "create_component", {"id": "tagger", "label": "Tag", "input_ports": [{"name": "dataset", "type": "Dataset"}],
                                             "output_ports": [{"name": "out", "type": "Dataset"}], "code": CODE,
                                             "workflow_id": wf["workflow_id"]}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    added = inv["data"]["added_to_workflow"]
    assert added["workflow_id"] == wf["workflow_id"]
    assert any(n["type"] == "custom.tagger" for n in e4.versions[added["version_id"]]["spec"]["nodes"])


def test_unknown_workflow_is_refused_before_creating_and_a_retry_reuses_the_component(env):
    reg, ctx, _, e4, admin = env
    wf = workflow(reg, ctx)
    args = {"id": "tagger2", "label": "Tag", "input_ports": [{"name": "dataset", "type": "Dataset"}],
            "output_ports": [{"name": "out", "type": "Dataset"}], "code": CODE}
    bad = dispatch(reg, "create_component", {**args, "workflow_id": "nope"}, ctx)
    assert bad["outcome"] == "invalid_args" and "tagger2" not in admin.docs["components"]
    name = e4.workflows[wf["workflow_id"]]["name"]
    assert dispatch(reg, "create_component", {**args, "workflow_id": name}, ctx)["data"]["created"] is True
    again = dispatch(reg, "create_component", {**args, "workflow_id": name}, ctx)
    assert again["outcome"] == "ok" and again["data"]["created"] is False and again["data"]["added_to_workflow"]


def test_stat_test_with_an_invented_id_and_no_columns_uses_the_user_message(env):
    reg, ctx, e1, *_ = env
    ctx.user_text = "Fais un test ANOVA de tenure_months selon contract et interprète le résultat."
    inv = dispatch(reg, "run_statistical_test", {"test_id": "anova_tenure_months"}, ctx)
    assert inv["outcome"] == "ok", inv.get("error")
    assert e1.calls[-1].endswith("/stat-tests/anova")
    assert e1.stat_bodies[-1] == {"value": "tenure_months", "group": "contract", "x": "tenure_months", "y": "contract"}
    listing = dispatch(reg, "list_admin_declarations", {"kind": "tests"}, ctx)
    assert "anova" in listing["data"]["declarations"]["built_in_tests_runnable_without_declaration"]
