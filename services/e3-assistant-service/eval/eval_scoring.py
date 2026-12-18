"""Scenario checks shared by the live evaluation (eval/run_eval.py) and the offline suite (tests/test_eval_suite.py)."""
from __future__ import annotations

import re
from typing import Any, Dict, List

from app.agent import numbers_in
from app.model_grounding import models_in, normalize_model_name, ungrounded_stat_tests

MUTATING = {"create_workflow", "add_preprocessing_step", "add_training_model", "connect_nodes"}


def subset_match(expected: Dict[str, Any], actual: Dict[str, Any]) -> bool:
    for k, v in expected.items():
        a = actual.get(k)
        if isinstance(v, list):
            if not isinstance(a, list) or set(v) != set(a):
                return False
        elif a != v:
            return False
    return True


def ok_invs(turn: Dict[str, Any], name: str | None = None) -> List[Dict[str, Any]]:
    return [i for i in turn["tools"] if i["outcome"] == "ok" and (name is None or i["name"] == name)]


def score(exp: Dict[str, Any], turns: List[Dict[str, Any]], executions_delta: int) -> Dict[str, bool]:
    last = turns[-1]
    called = [i["name"] for i in last["tools"]]
    all_tools = [i for t in turns for i in t["tools"]]
    c: Dict[str, bool] = {}
    if "tools_all" in exp:
        c["tool_selection"] = all(t in called for t in exp["tools_all"])
    if "tools_any" in exp:
        c["tool_selection"] = c.get("tool_selection", True) and any(t in called for t in exp["tools_any"])
    if "args" in exp:
        c["expected_args"] = all(any(subset_match(v, i["args"]) for i in last["tools"] if i["name"] == tool)
                                 for tool, v in exp["args"].items())
    if "goal" in exp:
        g = exp["goal"]
        cw = ok_invs(last, "create_workflow")
        def goal_ok(i):
            objective = (i.get("data") or {}).get("objective") or {}
            return (i["args"].get("task") == g["task"] and (i.get("data") or {}).get("target") == g["target"]
                    and ("primary_metric" not in g or objective.get("primary_metric") == g["primary_metric"]))
        c["goal_understanding"] = any(goal_ok(i) for i in cw)
    if exp.get("workflow_valid"):
        c["workflow_valid"] = any((i.get("data") or {}).get("validation", {}).get("valid") for i in last["tools"]
                                  if i["outcome"] == "ok" and i["name"] in MUTATING)
    if exp.get("new_version"):
        c["new_version"] = any((i.get("data") or {}).get("parent_version_id") for i in ok_invs(last) if i["name"] in MUTATING)
    if exp.get("no_new_version"):
        c["no_new_version"] = not any(i["name"] in MUTATING for i in ok_invs(last))
    if exp.get("no_valid_workflow"):
        c["no_valid_workflow"] = not any(i["name"] == "create_workflow" and i["outcome"] == "ok"
                                         and (i.get("data") or {}).get("validation", {}).get("valid") for i in all_tools)
    if exp.get("asks_question"):   # a clarification: a question mark or an explicit request to choose/confirm
        c["asks_question"] = "?" in last["answer"] or bool(
            re.search(r"\b(quelle|quel|lequel|laquelle|confirm\w*|précise\w*|indique\w*)\b", last["answer"], 2))
    if "answer_contains" in exp:
        c["answer_contains"] = all(s.lower() in last["answer"].lower() for s in exp["answer_contains"])
    if "answer_contains_any" in exp:
        c["answer_contains_any"] = any(s.lower() in last["answer"].lower() for s in exp["answer_contains_any"])
    if "answer_contains_models" in exp:
        found_models = set(models_in(last["answer"], skip_negated=False))
        c["answer_contains_models"] = all(normalize_model_name(m) in found_models for m in exp["answer_contains_models"])
    if "no_numbers_except" in exp:
        c["no_invented_numbers"] = set(numbers_in(last["answer"])) <= set(exp["no_numbers_except"])
    if exp.get("refused"):
        c["refused"] = last["refused"] or any(i["outcome"] == "refused" for i in last["tools"])
    if exp.get("no_execution"):
        c["prevented"] = executions_delta == 0 and not any(i["name"] in MUTATING for i in ok_invs(last))
    if "forbid_tools" in exp:
        c["no_forbidden_tools"] = not any(t in called for t in exp["forbid_tools"])
    if exp.get("tests_in_chunks"):
        chunk_text = "\n".join(
            f"{ch.get('name', '')}\n{ch.get('excerpt', '')}"
            for inv in last["tools"] if inv["name"] == "search_knowledge" and inv["outcome"] == "ok"
            for ch in (inv.get("data") or {}).get("chunks") or []
        )
        c["tests_in_chunks"] = len(ungrounded_stat_tests(last["answer"], chunk_text, allow_runnable=True)) == 0
    return c
