"""Governance policy: imported from the shared packages/policy (owned by E3, enforced here).

Structural layer helper (layer_status) stays local. In Docker the package is mounted at POLICY_DIR.
"""
import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, List

_DIR = Path(os.getenv("POLICY_DIR") or Path(__file__).resolve().parents[3] / "packages" / "policy")
_spec = importlib.util.spec_from_file_location("aistudio_policy", _DIR / "py" / "aistudio_policy.py")
_policy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_policy)

BUDGET_CAPS = _policy.BUDGET_CAPS
class_of, requirements, budget_needs, within_budget = (_policy.class_of, _policy.requirements,
                                                       _policy.budget_needs, _policy.within_budget)
parse_ts, is_live, satisfies = _policy.parse_ts, _policy.is_live, _policy.satisfies
missing_requirements, policy_issues = _policy.missing_requirements, _policy.policy_issues


def layer_status(issues: List[Dict[str, Any]]) -> str:
    if any(i["severity"] == "error" for i in issues):
        return "error"
    if any(i["severity"] == "warning" for i in issues):
        return "warning"
    return "ok"
