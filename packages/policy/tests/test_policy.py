"""packages/policy: classes × modes, approval requirements and their satisfaction."""
import datetime
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("aistudio_policy", ROOT / "py" / "aistudio_policy.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

CATALOG = {"data.dataset": {"operation_class": "L0"}, "data.split": {"operation_class": "L1"},
           "train.model": {"operation_class": "L2"}, "train.tune": {"operation_class": "L2"},
           "eval.final_test": {"operation_class": "L3"}}
SPEC = {"nodes": [{"id": "n1", "type": "data.dataset"}, {"id": "n2", "type": "data.split"},
                  {"id": "n3", "type": "train.model"},
                  {"id": "n4", "type": "train.tune", "params": {"budget": {"trials": 20, "max_minutes": 10}}},
                  {"id": "n5", "type": "eval.final_test"}]}
HASH = "h1"
FUTURE = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)).isoformat()
PAST = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1)).isoformat()


def approval(**kw):
    a = {"status": "active", "expires_at": FUTURE, "operation_classes": ["L2"], "content_hash": HASH,
         "scope": "version", "node_ids": [], "budget": None}
    a.update(kw)
    return a


def missing(mode, approvals, in_lineage=lambda a: False, h=HASH):
    return P.missing_requirements(SPEC, mode, approvals, h, in_lineage, CATALOG)


@pytest.mark.parametrize("cls,mode,allowed", [(c, m, c in ("L0", "L1")) for c in P.CLASSES for m in P.MODES])
def test_assistant_may_every_class_and_mode(cls, mode, allowed):
    assert P.assistant_may(cls, mode).allowed is allowed


def test_assistant_refuses_unknown_mode_and_class():
    assert not P.assistant_may("L0", "yolo").allowed and not P.assistant_may("L9", "auto").allowed


@pytest.mark.parametrize("mode,kinds", [("auto", ["plan", "individual"]), ("guided", ["step", "step", "individual"]),
                                         ("expert", ["click", "individual"])])
def test_requirements_per_mode(mode, kinds):
    assert [r["kind"] for r in P.requirements(SPEC, mode, CATALOG)] == kinds


def test_l3_is_always_individual_even_in_auto():
    l3 = [r for m in P.MODES for r in P.requirements(SPEC, m, CATALOG) if r["operation_class"] == "L3"]
    assert len(l3) == 3 and all(r["individual"] and r["node_ids"] == ["n5"] for r in l3)


def test_auto_plan_approval_needs_a_budget_that_covers_the_spec():
    small = approval(budget={"trials": 5, "max_minutes": 10, "models": 2})
    enough = approval(budget={"trials": 20, "max_minutes": 10, "models": 2})
    assert [r["kind"] for r in missing("auto", [small])] == ["plan", "individual"]
    assert [r["kind"] for r in missing("auto", [enough])] == ["individual"]   # never covers L3


def test_guided_step_approval_covers_only_its_nodes():
    assert [r["node_ids"] for r in missing("guided", [approval(node_ids=["n3"])])] == [["n4"], ["n5"]]


def test_expert_click_needs_no_prior_approval_but_l3_does():
    assert [r["kind"] for r in missing("expert", [])] == ["individual"]


def test_expired_revoked_or_other_hash_approvals_do_not_count():
    ok = {"budget": {"trials": 20, "max_minutes": 10, "models": 2}}
    for a in (approval(expires_at=PAST, **ok), approval(status="revoked", **ok), approval(content_hash="other", **ok)):
        assert "plan" in [r["kind"] for r in missing("auto", [a])]


def test_lineage_scope_carries_l2_to_a_derived_version_but_never_l3():
    a = approval(content_hash="parent", scope="lineage", operation_classes=["L2", "L3"], node_ids=["n5"],
                 budget={"trials": 20, "max_minutes": 10, "models": 2})
    assert [r["kind"] for r in missing("auto", [a], in_lineage=lambda _: True)] == ["individual"]


def test_policy_issues_and_budget_helpers():
    issues = P.policy_issues(SPEC, "expert", [], HASH, lambda a: False, CATALOG)
    assert [i["code"] for i in issues] == ["P_APPROVAL", "P_EXPERT"]
    assert P.budget_needs(SPEC) == {"trials": 20, "max_minutes": 10, "models": 2}
    assert not P.within_budget({"trials": 1, "max_minutes": 1, "models": 1}, None)


def test_matrix_matches_the_contracts_file_the_web_reads():
    c = json.loads((ROOT.parent / "contracts" / "policy.json").read_text(encoding="utf-8"))
    assert tuple(c["modes"]) == P.MODES and tuple(x["id"] for x in c["classes"]) == P.CLASSES
    assert {r["cls"]: {m: r[m] for m in P.MODES} for r in c["matrix"]} == P.MATRIX


def test_assistant_may_request_execution_only_in_auto_and_within_the_run_caps():
    assert P.assistant_may_request_execution("auto", 0, 0).allowed
    for mode in ("guided", "expert", "nope"):
        assert not P.assistant_may_request_execution(mode, 0, 0).allowed
    assert not P.assistant_may_request_execution("auto", P.AUTO_RUN_CAPS["per_turn"], 0).allowed
    d = P.assistant_may_request_execution("auto", 0, P.AUTO_RUN_CAPS["per_day"])
    assert not d.allowed and "24 h" in d.reason


def test_auto_defaults_stay_within_the_budget_caps():
    assert all(P.AUTO_TUNE_BUDGET[k] <= P.BUDGET_CAPS[k] for k in P.AUTO_TUNE_BUDGET)
    assert P.AUTO_PORTFOLIO_SIZE <= P.BUDGET_CAPS["models"]
