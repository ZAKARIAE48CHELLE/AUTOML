"""Shared governance policy (packages/policy): the L0–L3 × modes matrix E3 owns and E4 enforces.

In Docker the folder is mounted read-only at POLICY_DIR; locally the repository copy is used.
E3 uses `assistant_may` (its own tool gate) and `requirements` (the approvals it announces in proposals).
"""
import importlib.util
import os
from pathlib import Path

_DIR = Path(os.getenv("POLICY_DIR") or Path(__file__).resolve().parents[3] / "packages" / "policy")
_PATH = _DIR / "py" / "aistudio_policy.py"
if not _PATH.is_file():
    raise RuntimeError(f"Politique partagée introuvable : {_PATH} (montez packages/policy et définissez POLICY_DIR).")
_spec = importlib.util.spec_from_file_location("aistudio_policy", _PATH)
policy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(policy)

assistant_may, Decision, MODES = policy.assistant_may, policy.Decision, policy.MODES
