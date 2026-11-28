"""Reproducible export bundle (zip): manifest.json, workflow.json, locked requirements, generated scripts, README,
run.sh, report.json and SHA256SUMS.

Security: only repository templates (packages/contracts/export_templates) are used; node ids, types and params are
injected as escaped JSON string literals decoded with json.loads, never as code; archive paths are sanitised.
The zip is deterministic (sorted entries, fixed timestamps), so it is rebuilt on download instead of being stored.
"""
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from string import Template
from typing import Any, Dict, List, Tuple

from .contracts import contracts
from .executor import topo_order

TEMPLATES_DIR = Path(contracts.__file__).resolve().parent.parent / "export_templates"
# shortcut: placeholder pins until E2 publishes its training lockfile; then read it from packages/contracts.
LOCKED_REQUIREMENTS = ["numpy==1.26.4", "pandas==2.2.2", "scikit-learn==1.5.0", "xgboost==2.0.3"]
PYTHON_VERSION = "python==3.12"
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


def literal(value: Any) -> str:
    """A Python string literal holding the JSON of `value` (JSON string escaping is valid Python syntax)."""
    return json.dumps(json.dumps(value, sort_keys=True, ensure_ascii=True), ensure_ascii=True)


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(s))[:60] or "node"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _template(node_type: str) -> Tuple[str, str]:
    path = TEMPLATES_DIR / f"{node_type}.py.tmpl"
    if not path.is_file():
        path = TEMPLATES_DIR / "_placeholder.py.tmpl"
    text = path.read_text(encoding="utf-8")
    return text, f"{path.name}@sha256:{_sha(text.encode())[:12]}"


def _readme(manifest: Dict[str, Any], scripts: List[str]) -> str:
    lim = "\n".join(f"- {x}" for x in manifest["limitations"]) or "- Aucune."
    steps = "\n".join(f"{i + 1}. `{s}`" for i, s in enumerate(scripts))
    return (f"# Export {manifest['export_id']}\n\n"
            f"Workflow version `{manifest['workflow_version_id']}` ({manifest['content_hash']}), "
            f"execution `{manifest['execution_id']}`.\n\n"
            "## Contents\n\n- `manifest.json`: ExportManifest (refs, configs, seeds, environment, code checksums)\n"
            "- `workflow.json`: the exact workflow spec\n- `requirements.txt`: locked dependencies\n"
            "- `scripts/`: one generated script per node, in execution order\n- `report.json`: node results of the execution\n"
            "- `run.sh`: verifies checksums, installs dependencies, runs the scripts\n"
            "- `SHA256SUMS`: checksums of every file except manifest.json and itself; "
            "`manifest.integrity` is the sha256 of SHA256SUMS\n\n"
            f"## Steps\n\n{steps}\n\n## Run\n\n```sh\nsh run.sh\n```\n\n## Limitations\n\n{lim}\n")


def build(manifest: Dict[str, Any], version: Dict[str, Any], execution: Dict[str, Any]) -> Tuple[Dict[str, bytes], Dict[str, Any]]:
    """Returns the bundle files and the completed manifest (code checksums + integrity)."""
    spec = version["spec"]
    nodes = {n["id"]: n for n in spec["nodes"]}
    files: Dict[str, bytes] = {}
    code, scripts = [], []
    for i, nid in enumerate(topo_order(spec), start=1):
        n = nodes[nid]
        tpl, tpl_id = _template(n["type"])
        text = Template(tpl).substitute(template_id=literal(tpl_id), node_id=literal(nid), node_type=literal(n["type"]),
                                        params=literal(n.get("params") or {}))
        path = f"scripts/{i:02d}_{safe_name(nid)}.py"
        files[path] = text.encode("utf-8")
        scripts.append(path)
        code.append({"path": path, "sha256": _sha(files[path]), "template_id": tpl_id})
    files["workflow.json"] = json.dumps({"workflow_version_id": version["id"], "content_hash": version["content_hash"], "spec": spec},
                                        indent=2, sort_keys=True).encode()
    files["requirements.txt"] = ("\n".join(LOCKED_REQUIREMENTS) + "\n").encode()
    files["report.json"] = json.dumps({"execution_id": execution["id"], "status": execution["status"],
                                       "node_runs": [{k: r.get(k) for k in ("node_id", "status", "cached", "result_refs", "error")}
                                                     for r in execution["node_runs"]]}, indent=2, sort_keys=True).encode()
    run = ["#!/usr/bin/env sh", "set -eu", 'cd "$(dirname "$0")"', "sha256sum -c SHA256SUMS",
           "python -m pip install --quiet -r requirements.txt"] + [f"python {s}" for s in scripts]
    files["run.sh"] = ("\n".join(run) + "\n").encode()
    full = {**manifest, "code": code, "environment": [PYTHON_VERSION, *LOCKED_REQUIREMENTS]}
    files["README.md"] = _readme(full, scripts).encode("utf-8")
    sums = "".join(f"{_sha(files[p])}  {p}\n" for p in sorted(files)).encode()
    files["SHA256SUMS"] = sums
    full["integrity"] = f"sha256:{_sha(sums)}"
    files["manifest.json"] = json.dumps(full, indent=2, sort_keys=True).encode()
    return files, full


def zip_bytes(files: Dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(files):
            info = zipfile.ZipInfo(path, date_time=_ZIP_DATE)
            info.external_attr = (0o755 if path == "run.sh" else 0o644) << 16
            z.writestr(info, files[path], compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()
