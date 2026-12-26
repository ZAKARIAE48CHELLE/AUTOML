"""Phase 2 — tool registry and dispatcher: typed args, explicit authorization, project scope, logging."""
import pytest

from app import audit
from app.database import SessionLocal
from app.models import ToolInvocationModel
from app.policy import assistant_may
from app.tools import ToolContext, build_registry, dispatch
from app.tools.registry import Registry, Tool
from fakes import DSV, OTHER, PROJECT, make_clients


@pytest.fixture
def env():
    clients, e1, e2, e4 = make_clients()
    return build_registry(), ToolContext(project_id=PROJECT, mode="guided", clients=clients, turn_id="turn_t"), e1, e4


def test_every_registered_tool_is_l0_or_l1_with_a_typed_flat_schema(env):
    reg = env[0]
    assert {"list_datasets", "get_dataset_profile", "list_models", "list_node_types", "get_workflow"} <= set(reg.names())
    for t in reg.all():
        assert t.op_class in ("L0", "L1")
        schema = t.args_schema()
        assert schema["type"] == "object" and "$defs" not in str(schema) and "$ref" not in str(schema)
    with pytest.raises(ValueError):
        Registry().add(Tool("train", "x", type(reg.get("list_datasets").args_model), "L2", "E2", lambda a, c: None))


@pytest.mark.parametrize("op,mode,allowed", [(c, m, c in ("L0", "L1")) for c in ("L0", "L1", "L2", "L3")
                                             for m in ("auto", "guided", "expert")])
def test_assistant_policy_matrix(op, mode, allowed):
    assert assistant_may(op, mode).allowed is allowed


def test_read_profile_returns_aggregates_and_evidence_never_rows(env):
    reg, ctx, e1, _ = env
    inv = dispatch(reg, "get_dataset_profile", {"dataset_version_id": DSV}, ctx)
    assert inv["outcome"] == "ok" and inv["authorization"]["allowed"]
    assert inv["data"]["rows"] == 200 and inv["data"]["n_columns_with_missing"] == 1
    assert any(e["source_id"] == f"{DSV}#monthly_charges" for e in inv["evidence"])
    assert all("/preview" not in c for c in e1.calls)          # no raw rows are ever fetched


def test_context_dataset_is_used_when_args_omit_it(env):
    reg, ctx, _, _ = env
    ctx.dataset_version_id = DSV
    assert dispatch(reg, "get_dataset_schema", {}, ctx)["data"]["n_columns"] == 5


def test_unknown_tool_is_refused_and_audited(env):
    reg, ctx, e1, _ = env
    n = len(audit.events(ctx.project_id))
    inv = dispatch(reg, "run_sql", {"query": "DROP TABLE users"}, ctx)
    assert inv["outcome"] == "refused" and inv["error"]["code"] == "TOOL_NOT_ALLOWED"
    last = audit.latest(ctx.project_id)
    assert last["action"] == "tool_refused" and len(audit.events(ctx.project_id)) == n + 1
    assert e1.calls == []


def test_invalid_args_are_rejected_before_any_http_call(env):
    reg, ctx, e1, _ = env
    inv = dispatch(reg, "list_models", {"task": "teleportation"}, ctx)
    assert inv["outcome"] == "invalid_args" and inv["error"]["code"] == "INVALID_ARGS"
    inv = dispatch(reg, "get_dataset_profile", {"dataset_version_id": DSV, "sql": "1=1"}, ctx)   # extra field
    assert inv["outcome"] == "invalid_args"
    assert e1.calls == []


def test_other_projects_resources_are_refused(env):
    reg, ctx, _, _ = env
    inv = dispatch(reg, "get_dataset_profile", {"dataset_version_id": "dsv_foreign"}, ctx)
    assert inv["outcome"] == "refused" and inv["error"]["code"] == "FORBIDDEN_SCOPE"
    inv = dispatch(reg, "get_experiment", {"run_id": "run_secret"}, ctx)
    assert inv["outcome"] == "refused"
    runs = dispatch(reg, "list_experiments", {}, ctx)["data"]["runs"]
    assert [r for r in runs if "run_secret" in r] == [] and len(runs) == 1     # filtered to the caller's project


def test_service_errors_are_reported_not_hidden(env):
    reg, ctx, _, _ = env
    inv = dispatch(reg, "get_dataset_profile", {"dataset_version_id": "dsv_missing"}, ctx)
    assert inv["outcome"] == "error" and inv["error"]["code"] == "NOT_FOUND" and inv["error"]["owner"] == "E1"


def test_every_invocation_is_persisted(env):
    reg, ctx, _, _ = env
    ctx.turn_id = "turn_persist"
    dispatch(reg, "list_datasets", {}, ctx)
    dispatch(reg, "delete_everything", {}, ctx)
    with SessionLocal() as db:
        rows = db.query(ToolInvocationModel).filter_by(turn_id="turn_persist").all()
    assert sorted((r.name, r.outcome) for r in rows) == [("delete_everything", "refused"), ("list_datasets", "ok")]
    ok = next(r for r in rows if r.outcome == "ok")
    assert ok.authorization_json["allowed"] and ok.operation_class == "L0" and ok.result_json["n_datasets"] == 2


def test_e4_and_e2_read_tools(env):
    reg, ctx, _, _ = env
    nt = dispatch(reg, "list_node_types", {}, ctx)["data"]["node_types"]
    assert {n["type"] for n in nt} >= {"data.split", "train.model"}
    models = dispatch(reg, "list_models", {"task": "regression"}, ctx)["data"]["models"]
    assert "linear_regression" in {m["model_id"] for m in models}
    assert dispatch(reg, "list_workflows", {}, ctx)["data"]["n_workflows"] == 0
    assert OTHER != PROJECT
