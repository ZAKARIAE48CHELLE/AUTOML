"""Reproducibility proof: runs the bundle's own generated scripts and checks that every re-trained model gives back the
recorded main metric.

Only scripts of built-in node types run here (they are repository templates filled with JSON literals). Scripts that
embed admin code (custom.*) are skipped: that code only ever runs in the sandbox-runner.
"""
import json
import os
import subprocess  # noqa: S404 - runs generated repository templates, see module docstring
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_TIMEOUT_S = float(os.getenv("E4_REPRO_SCRIPT_TIMEOUT_S", "900"))


def _write(files: Dict[str, bytes], root: Path) -> None:
    for rel, data in files.items():
        target = (root / rel).resolve()
        if root.resolve() not in target.parents:  # archive paths are ours, but never write outside the sandbox directory
            raise ValueError(f"unsafe path {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def verify(files: Dict[str, bytes], manifest: Dict[str, Any], env: Dict[str, str]) -> Dict[str, Any]:
    custom = {c["path"] for c in manifest["code"] if str(c.get("template_id", "")).startswith("custom.")}
    scripts = [c["path"] for c in manifest["code"] if c["path"] not in custom and c["path"] != "scripts/_runtime.py"]
    checks: List[Dict[str, Any]] = []
    errors: List[str] = []
    with tempfile.TemporaryDirectory(prefix="e4-repro-") as tmp:
        root = Path(tmp)
        _write(files, root)
        run_env = {**{k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME")}, **env,
                   "AISTUDIO_RUN_ID": f"verify-{uuid.uuid4().hex[:8]}", "AISTUDIO_POLL_S": "0.5"}
        for rel in scripts:
            try:
                # -E -s, not -I: isolated mode would drop the script directory (where _runtime lives) from sys.path
                p = subprocess.run([sys.executable, "-E", "-s", rel], cwd=root, env=run_env, capture_output=True, text=True,
                                   timeout=SCRIPT_TIMEOUT_S, check=False)  # noqa: S603 - fixed interpreter, generated script
            except subprocess.TimeoutExpired:
                errors.append(f"{rel}: timeout")
                break
            for line in p.stdout.splitlines():
                if line.startswith("REPRO "):
                    checks.append(json.loads(line[6:]))
            if p.returncode != 0:
                errors.append(f"{rel}: {(p.stderr or p.stdout).strip()[-400:]}")
                break  # later steps depend on this one
    compared = [c for c in checks if c.get("match") is not None]
    if errors or any(c["match"] is False for c in compared):
        status = "failed"
    elif compared:
        status = "verified"
    else:
        status = "not_verifiable"
    return {"status": status, "checks": checks, "errors": errors}
