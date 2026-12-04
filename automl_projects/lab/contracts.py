"""Shared rules: libraries, IDs, control validation and JSON files.

This module runs inside every environment, so it uses only the standard library
and must stay compatible with Python 3.9.
"""
import json
import os
import re
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get("LAB_RUNS_DIR", str(ROOT / "runs")))
SPLITS_DIR = RUNS_DIR / "_splits"
UPLOADS_DIR = RUNS_DIR / "_uploads"
ENVS_DIR = Path(os.environ.get("LAB_ENVS_DIR", "/opt/envs"))

TASKS = ("binary", "multiclass", "regression")

# library id -> (project folder, environment name)
LIBRARIES = {
    "baseline": ("lab/baseline", "server"),
    "01_autogluon": ("01_autogluon_project", "autogluon"),
    "02_flaml": ("02_flaml_project", "flaml"),
    "03_h2o_automl": ("03_h2o_automl_project", "h2o"),
    "04_pycaret": ("04_pycaret_project", "pycaret"),
    "05_tpot": ("05_tpot_project", "tpot"),
    "06_autosklearn": ("06_autosklearn_project", "autosklearn"),
    "07_tabpfn": ("07_tabpfn_project", "tabpfn"),
    "08_agentic_automl": ("08_agentic_automl_project", "agentic"),
}

# Libraries that passed every check in tests/full_test.py on 2026-12-01 (PyCaret after a fix and a rerun).
# This means the lab works with them, not that their models are good. ai-studio was off during these tests.
# Add an ID here only after those checks pass.
FULLY_TESTED = {"01_autogluon", "02_flaml", "03_h2o_automl", "04_pycaret", "05_tpot", "06_autosklearn",
                "07_tabpfn", "08_agentic_automl"}

_ID = re.compile(r"^[0-9a-f]{12}$")


class LabError(Exception):
    """An expected error with a message that is safe and useful to show to the user."""


def new_id():
    return uuid.uuid4().hex[:12]


def check_id(value):
    """IDs become folder names, so anything unexpected (such as '../') is refused."""
    if not isinstance(value, str) or not _ID.match(value):
        raise LabError("Invalid ID.")
    return value


def run_dir(run_id):
    return RUNS_DIR / check_id(run_id)


def split_dir(split_id):
    return SPLITS_DIR / check_id(split_id)


def library_folder(library):
    if library not in LIBRARIES:
        raise LabError("Unknown library: %s" % library)
    return ROOT / LIBRARIES[library][0]


def env_python(library):
    if library not in LIBRARIES:
        raise LabError("Unknown library: %s" % library)
    return ENVS_DIR / LIBRARIES[library][1] / "bin" / "python"


def read_json(path):
    with open(str(path), encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    """Write to a temporary file, then rename it, so readers never see half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(str(tmp), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(str(tmp), str(path))


def library_status(library):
    """ready / not_available with the real reason, plus a testing label."""
    status = _availability(library)
    status["testing"] = "tested" if library in FULLY_TESTED else "not tested yet"
    return status


def _availability(library):
    folder = library_folder(library)
    if not (folder / "adapter.py").exists() or not (folder / "controls.json").exists():
        return {"status": "not_available", "reason": "Real training has not been added for this library yet."}
    if not env_python(library).exists():
        return {"status": "not_available", "reason": "Its Python environment is not installed in this container."}
    return {"status": "ready", "reason": ""}


def load_controls(library):
    return read_json(library_folder(library) / "controls.json")


def validate_controls(schema, values, task):
    """Return a complete set of settings, or raise LabError. Values are never silently changed."""
    values = dict(values or {})
    specs = {c["name"]: c for c in schema["controls"]}
    unknown = sorted(set(values) - set(specs))
    if unknown:
        raise LabError("Unknown settings: %s" % ", ".join(unknown))
    return {name: _check_value(spec, values.get(name, spec["default"]), task) for name, spec in specs.items()}


def _check_value(spec, value, task):
    name, kind = spec["name"], spec["type"]
    # Some choices only work for some tasks (for example, ROC AUC for binary classification).
    option_tasks = spec.get("option_tasks", {})
    for option in value if isinstance(value, list) else [value]:
        if isinstance(option, str) and task not in option_tasks.get(option, [task]):
            raise LabError("%s: '%s' can't be used for %s." % (name, option, task))
    if kind == "bool":
        if not isinstance(value, bool):
            raise LabError("%s must be true or false." % name)
        return value
    if kind in ("int", "float"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise LabError("%s must be a number." % name)
        if kind == "int":
            if int(value) != value:
                raise LabError("%s must be a whole number." % name)
            value = int(value)
        if not (spec["min"] <= value <= spec["max"]):
            raise LabError("%s must be between %s and %s." % (name, spec["min"], spec["max"]))
        return value
    if kind == "choice":
        if value not in spec["options"]:
            raise LabError("%s must be one of: %s" % (name, ", ".join(map(str, spec["options"]))))
        return value
    if kind == "multi":
        if not isinstance(value, list) or not value:
            raise LabError("%s needs at least one choice." % name)
        bad = [v for v in value if v not in spec["options"]]
        if bad:
            raise LabError("%s has unknown choices: %s" % (name, ", ".join(map(str, bad))))
        return [v for v in spec["options"] if v in value]
    raise LabError("Unsupported setting type: %s" % kind)
