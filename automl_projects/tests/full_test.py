"""Test the whole lab with real runs and save everything in one log file.

    python tests/full_test.py                     all the tests
    python tests/full_test.py --only 02_flaml     all the general tests, but only these libraries
                                                  (separate several with commas)

The lab must already be running, with no active jobs. Don't use it or change any files during
the tests. Ctrl+C stops the tests and cancels only the jobs they started.

Log: runs/_test_logs/full_test_<date>.log     Nothing is deleted, so test runs stay in runs/.
These tests check that the lab works. Their scores can't show which library is best.

This file also runs inside the container (--inside MODE), so it must work on Python 3.9.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
URL = "http://127.0.0.1:8600"
OLLAMA = "http://127.0.0.1:11434"
MARKER = "TEST_RESULT:"
SECRET = "PRIVATE_CATEGORY"  # in the test data's text values; it must never reach the LLM
TOLERANCE = 1e-4
HARD_LIMIT_S = 900
ACTIVE = ("queued", "running")
TASKS = ("binary", "multiclass", "regression")
METRIC = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}

# library -> environment, settings file, and two groups of settings.
# Each group has the settings to send, then the values expected in the settings file.
# Group A is used for the three CSV tasks, and group B for the library's own dataset.
LIBRARIES = {
    "01_autogluon": ("autogluon", "autogluon_settings.json",
                     ({"time_limit_s": 30, "models": ["GBM", "RF"]},
                      {"time_limit": 30, "hyperparameters": {"GBM": {}, "RF": {}}, "num_bag_folds": 0}),
                     ({"time_limit_s": 40, "models": ["RF", "XT"], "bag_folds": 2},
                      {"time_limit": 40, "hyperparameters": {"RF": {}, "XT": {}}, "num_bag_folds": 2})),
    "02_flaml": ("flaml", "flaml_settings.json",
                 ({"time_limit_s": 10, "n_splits": 3},
                  {"time_budget": 10, "n_splits": 3, "hpo_method": "cfo", "eval_method": "cv"}),
                 ({"time_limit_s": 15, "estimators": ["rf", "extra_tree"], "search_method": "random",
                   "eval_method": "holdout"},
                  {"time_budget": 15, "estimator_list": ["rf", "extra_tree"], "hpo_method": "random",
                   "eval_method": "holdout"})),
    "03_h2o_automl": ("h2o", "h2o_settings.json",
                      ({"time_limit_s": 40, "max_models": 2, "algorithms": ["GLM", "GBM"], "n_splits": 3},
                       {"max_runtime_secs": 40, "max_models": 2, "include_algos": ["GLM", "GBM"], "nfolds": 3}),
                      ({"time_limit_s": 60, "max_models": 3, "algorithms": ["GLM", "DRF", "StackedEnsemble"],
                        "n_splits": 4},
                       {"max_runtime_secs": 60, "max_models": 3,
                        "include_algos": ["GLM", "DRF", "StackedEnsemble"], "nfolds": 4})),
    "04_pycaret": ("pycaret", "pycaret_settings.json",
                   ({"time_limit_s": 60, "models": ["linear", "random_forest"], "tuning_trials": 0, "n_splits": 3},
                    {"setup.fold": 3, "setup.normalize": True, "tuning_trials": 0}),
                   ({"time_limit_s": 90, "models": ["linear", "tree"], "tuning_trials": 2, "n_splits": 4,
                     "normalize": False},
                    {"setup.fold": 4, "setup.normalize": False, "tuning_trials": 2})),
    "05_tpot": ("tpot", "tpot_settings.json",
                ({"generations": 1, "population_size": 4, "time_limit_s": 90, "n_splits": 2},
                 {"generations": 1, "population_size": 4, "cv": 2}),
                ({"generations": 2, "population_size": 6, "time_limit_s": 120, "n_splits": 3},
                 {"generations": 2, "population_size": 6, "cv": 3})),
    "06_autosklearn": ("autosklearn", "autosklearn_settings.json",
                       ({"time_limit_s": 45, "pipeline_limit_s": 15, "metalearning_starts": 0, "ensemble_size": 3},
                        {"time_left_for_this_task": 45, "initial_configurations_via_metalearning": 0,
                         "ensemble_kwargs.ensemble_size": 3, "resampling_strategy": "holdout"}),
                       ({"time_limit_s": 75, "pipeline_limit_s": 20, "metalearning_starts": 2, "ensemble_size": 5,
                         "eval_method": "cv", "n_splits": 2},
                        {"time_left_for_this_task": 75, "initial_configurations_via_metalearning": 2,
                         "ensemble_kwargs.ensemble_size": 5, "resampling_strategy": "cv",
                         "resampling_strategy_arguments.folds": 2})),
    "07_tabpfn": ("tabpfn", "tabpfn_settings.json",
                  ({"context_rows": 100, "n_estimators": 1, "measure_context": True},
                   {"context_rows": 100, "n_estimators": 1, "device": "cpu", "model_version": "v2"}),
                  ({"context_rows": 60, "n_estimators": 2, "measure_context": False},
                   {"context_rows": 60, "n_estimators": 2, "device": "cpu", "model_version": "v2"})),
    # Agentic has no settings file, so its saved LLM prompts are checked instead.
    "08_agentic_automl": ("agentic", None,
                          ({"rounds": 2, "candidates_per_round": 1, "n_splits": 3}, {}),
                          ({"rounds": 1, "candidates_per_round": 2, "n_splits": 2}, {})),
}

NOT_COVERED = [
    "The dashboard in a real browser (clicks, layout and how text is displayed).",
    "Streamlit and the port 8501 app while running. Only the 8501 app's source code is checked.",
    "Stopping the real Ollama. A fake LLM and a closed port are used, so your Ollama isn't stopped.",
    "Row-by-row comparison with the training process, which doesn't save its test predictions. Instead, the "
    "reloaded model's scores are compared with the saved scores, and one row is predicted in two new processes.",
    "Proof of what happens inside each library. The settings file is saved just before the library is called.",
    "Every possible combination of settings, very large datasets and very long runs.",
    "Which library is best. These runs are too small for that.",
]


# ========================================================= inside the container
def inside_reload(run_id):
    """Load a saved model in its own environment, then calculate its test scores again."""
    import numpy as np

    from lab.contracts import read_json, run_dir
    from lab.evaluate import score, timed_predict
    from lab.frames import load_part
    from lab.runner import environment_info, load_adapter

    class NoLog:  # don't change the run's saved events
        def add(self, *args, **kwargs):
            pass

    environment_info()  # fails if torch can see a GPU
    folder = run_dir(run_id)
    config = read_json(folder / "config.json")
    X, y, meta = load_part(config["split_id"], "test")
    adapter = load_adapter(config["library"])(meta, config["controls"], folder, NoLog())
    adapter.load(folder / "model")
    pred, _ = timed_predict(adapter.predict, X, meta)
    one, _ = timed_predict(adapter.predict, X.iloc[[0]].reset_index(drop=True), meta)

    # These formulas don't use the lab's scoring code.
    if meta["task"] == "regression":
        own = {"rmse": math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(y, pred)) / len(y))}
    else:
        own = {"accuracy": sum(int(p.argmax()) == int(t) for p, t in zip(pred, y)) / len(y)}
    row = {}
    for name in X.columns:
        value = X.iloc[0][name]
        missing = value is None or (isinstance(value, float) and math.isnan(value))
        row[name] = None if missing else (float(value) if isinstance(value, (float, np.floating)) else str(value))
    out = {"scores": score(y, pred, meta), "own": own, "row": row,
           "one": np.asarray(one, dtype=float).reshape(-1).tolist()}
    if config["library"] == "03_h2o_automl":
        import h2o
        h2o.cluster().shutdown()
    return out


def inside_processes(_):
    """List training, prediction and H2O processes that are still running."""
    import psutil

    found = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        line = " ".join(p.info["cmdline"] or [])
        in_library = "/opt/envs/" in line and "/opt/envs/server/" not in line
        if p.info["pid"] != os.getpid() and (
                in_library or "lab.runner" in line or "lab.predict" in line or "java" in line.lower()):
            found.append("%d %s" % (p.info["pid"], line[:150]))
    return {"processes": found, "gpu_devices": sorted(str(p) for p in Path("/dev").glob("nvidia*"))}


def refused(action, error):
    try:
        action()
    except error as e:
        return [True, str(e)[:160]]
    return [False, "it was accepted"]


def inside_unit(_):
    """Check the shared rules. LAB_RUNS_DIR must be a temporary folder, not the real runs folder."""
    from lab import contracts, data
    from lab.contracts import LabError
    from lab.events import EventLog
    from lab.frames import load_part

    if not str(contracts.RUNS_DIR).startswith("/tmp/"):
        raise RuntimeError("LAB_RUNS_DIR must be inside /tmp.")
    contracts.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    try:
        schema = contracts.load_controls("02_flaml")
        for name, values in (("unknown name", {"nope": 1}), ("too large", {"time_limit_s": 10 ** 9}),
                             ("wrong type", {"ensemble": "yes"}), ("decimal for a whole number", {"seed": 1.5}),
                             ("empty list", {"estimators": []}), ("wrong option", {"search_method": "magic"}),
                             ("wrong task", {"metric": "rmse"})):
            out["setting refused: " + name] = refused(
                lambda v=values: contracts.validate_controls(schema, v, "binary"), LabError)
        for bad in ("../../etc", "ABCDEF123456", "", None, "0" * 13):
            out["ID refused: %r" % (bad,)] = refused(lambda b=bad: contracts.check_id(b), LabError)

        log = EventLog(contracts.RUNS_DIR)
        out["event refused: unknown source"] = refused(lambda: log.add("invented", "x", "x"), ValueError)
        out["event refused: library without evidence"] = refused(lambda: log.add("library", "x", "x"), ValueError)
        out["event refused: derived without a rule"] = refused(lambda: log.add("derived", "x", "x"), ValueError)

        out["CSV refused: over 50 MB"] = refused(
            lambda: data.save_upload("big.csv", b"a" * (data.MAX_BYTES + 1)), LabError)
        out["CSV refused: over 50,000 rows"] = refused(
            lambda: data.save_upload("rows.csv", b"a,b\n" + b"1,2\n" * (data.MAX_ROWS + 1)), LabError)

        split = data.create_split("synthetic:02_flaml", "loan_status", "binary", [], 200)
        load_part(split["id"], "test")
        with open(str(contracts.split_dir(split["id"]) / "test.csv"), "a") as f:
            f.write("\n")
        out["changed test file refused"] = refused(lambda: load_part(split["id"], "test"), LabError)

        contracts.ENVS_DIR = Path("/tmp/no-such-environments")
        status = contracts.library_status("02_flaml")
        out["missing environment is reported"] = [
            status["status"] == "not_available" and bool(status["reason"]), status["reason"]]
        from lab.jobs import JobManager
        out["job refused: missing environment"] = refused(
            lambda: JobManager().submit("02_flaml", split["id"], {}), LabError)
    finally:
        shutil.rmtree(str(contracts.RUNS_DIR))  # only the temporary folder checked above
    return out


def inside_agent(_):
    """Check the LLM plan rules with a fake LLM. Ollama isn't contacted."""
    import tempfile

    sys.path.insert(0, str(ROOT / "08_agentic_automl_project"))
    from agent_system import ALLOWED, OllamaPlanner, PlanError, first_messages

    allowed = {"ridge": ALLOWED["regression"]["ridge"]}

    def plan(model="ridge", params=None, count=1, **extra):
        item = {"model": model, "params": {"alpha": 1.0} if params is None else params, "reason": "test"}
        return json.dumps(dict({"summary": "test", "candidates": [item] * count}, **extra))

    class FakeReply:
        status_code, text = 200, ""

        def __init__(self, content):
            self.content = content

        def json(self):
            return {"message": {"content": self.content}}

    class FakeLLM:
        def __init__(self, replies):
            self.replies, self.calls = list(replies), 0

        def post(self, path, json=None):
            self.calls += 1
            return FakeReply(self.replies.pop(0))

    out = {}
    with tempfile.TemporaryDirectory() as folder:
        def ask(replies, name):
            fake, log = FakeLLM(replies), Path(folder) / name
            planner = OllamaPlanner("http://unused", "fake", 42, 1, log, http=fake)
            try:
                result = planner.plan(first_messages({}, allowed, 1), allowed, 1, 1)
            except PlanError as e:
                result = e
            return result, fake.calls, len(log.read_text(encoding="utf-8").splitlines())

        bad_plans = {"model not allowed": plan(model="random_forest"), "unknown setting": plan(params={"code": 1}),
                     "value too large": plan(params={"alpha": 1e9}), "extra code field": plan(code="print(1)"),
                     "too many candidates": plan(count=2), "not JSON": "import os"}
        for i, (name, bad) in enumerate(bad_plans.items()):
            result, calls, lines = ask([bad] * 3, "bad%d.jsonl" % i)
            out["plan refused: " + name] = [isinstance(result, PlanError) and calls == lines == 3,
                                            "%d calls, %d saved, %s" % (calls, lines, str(result)[:120])]
        result, calls, lines = ask(["not JSON", plan()], "repair.jsonl")
        out["a valid repaired plan is accepted"] = [
            not isinstance(result, PlanError) and result[1] == 1 and calls == lines == 2, "%d calls" % calls]
        closed = OllamaPlanner("http://127.0.0.1:9", "fake", 42, 1, Path(folder) / "closed.jsonl")
        out["clear error when the LLM can't be reached"] = refused(
            lambda: closed.plan(first_messages({}, allowed, 1), allowed, 1, 1), PlanError)
    return out


def run_inside(mode, value):
    modes = {"reload": inside_reload, "processes": inside_processes, "unit": inside_unit, "agent": inside_agent}
    print("\n" + MARKER + json.dumps(modes[mode](value)), flush=True)


# ================================================================ on Windows
class Report:
    def __init__(self):
        folder = RUNS / "_test_logs"
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / time.strftime("full_test_%Y%m%d_%H%M%S.log")
        self.file = open(str(self.path), "w", encoding="utf-8")
        self.section_name = "start"
        self.results = []  # (section, status, name, detail)

    def line(self, text=""):
        stamped = time.strftime("%H:%M:%S ") + text
        print(stamped, flush=True)
        self.file.write(stamped + "\n")
        self.file.flush()

    def section(self, name):
        self.section_name = name
        self.line()
        self.line("=== %s ===" % name)

    def add(self, status, name, detail=""):
        self.results.append((self.section_name, status, name, str(detail)))
        self.line("[%s] %s%s" % (status, name, " | %s" % detail if detail != "" else ""))

    def check(self, ok, name, detail=""):
        self.add("PASS" if ok else "FAIL", name, detail)
        return bool(ok)

    def block(self, title, text, lines=30):
        self.line("--- %s (last %d lines) ---" % (title, lines))
        for item in str(text).splitlines()[-lines:]:
            self.line("    " + item[:400])
        self.line("--- end ---")

    def summary(self, finished, seconds):
        self.section("SUMMARY")
        self.line("Tests %s after %.1f minutes" % ("FINISHED" if finished else "DID NOT FINISH", seconds / 60))
        names = []
        for section, _, _, _ in self.results:
            if section not in names:
                names.append(section)
        for section in names:
            count = {s: sum(r[0] == section and r[1] == s for r in self.results)
                     for s in ("PASS", "FAIL", "WARN", "SKIP")}
            self.line("%-32s %s" % (section, "  ".join("%s %d" % pair for pair in count.items())))
        for status in ("FAIL", "WARN", "SKIP"):
            found = [r for r in self.results if r[1] == status]
            self.line("%s: %d" % (status, len(found)))
            for section, _, name, detail in found:
                self.line("  - [%s] %s | %s" % (section, name, detail[:300]))
        self.line("NOT COVERED by this script:")
        for item in NOT_COVERED:
            self.line("  - " + item)
        failed = any(r[1] == "FAIL" for r in self.results)
        self.line("OVERALL: " + ("INCOMPLETE" if not finished else "FAILED" if failed else "PASSED"))
        self.file.close()
        return finished and not failed


class Tests:
    def __init__(self, report, libraries):
        self.r, self.libraries = report, libraries
        self.started_runs = []
        self.splits = {}
        self.baselines = {}

    # ------------------------------------------------------------- helpers
    def http(self, path, body=None, raw=None, headers=None, base=URL):
        """Return (status, JSON or text). Error responses are returned, not raised."""
        payload = raw if raw is not None else None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(base + path, data=payload,
                                         headers=dict({"Content-Type": "application/json"}, **(headers or {})))
        try:
            with urllib.request.urlopen(request, timeout=240) as response:
                status, text = response.status, response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            status, text = e.code, e.read().decode("utf-8", "replace")
        try:
            return status, json.loads(text)
        except ValueError:
            return status, text

    def need(self, path, body=None, raw=None):
        status, answer = self.http(path, body, raw)
        if status >= 400:
            raise RuntimeError("%s returned %d: %s" % (path, status, str(answer)[:300]))
        return answer

    def command(self, args, timeout=120):
        done = subprocess.run(args, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=timeout)
        output = done.stdout.decode("utf-8", "replace")
        if done.returncode:
            raise RuntimeError("%s failed: %s" % (" ".join(args[:4]), (
                done.stderr.decode("utf-8", "replace") + output)[-1500:]))
        return output

    def inside(self, env, mode, value="", variables=None):
        settings = {"PYTHONPATH": "/app", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
                    "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                    "MKL_NUM_THREADS": "2", "LOKY_MAX_CPU_COUNT": "2"}
        settings.update(variables or {})
        args = ["docker", "compose", "exec", "-T", "-w", "/tmp"]
        for name, setting in settings.items():
            args += ["-e", "%s=%s" % (name, setting)]
        # "timeout" also stops the process inside the container, not just the Docker command.
        args += ["lab", "timeout", "-k", "10", "300", "/opt/envs/%s/bin/python" % env,
                 "/app/tests/full_test.py", "--inside", mode, "--value", value]
        for line in reversed(self.command(args, 330).splitlines()):
            if line.startswith(MARKER):
                return json.loads(line[len(MARKER):])
        raise RuntimeError("The %s check didn't return a result." % mode)

    def safely(self, name, action, *args):
        """Run one group of tests. If it crashes, log the error and continue with the next group."""
        try:
            return action(*args)
        except Exception as e:
            self.r.add("FAIL", name + " crashed", "%s: %s" % (type(e).__name__, str(e)[:500]))
            self.r.block("traceback", traceback.format_exc())
        return None

    def start(self, library, split_id, settings):
        run = self.need("/api/runs", {"library": library, "split_id": split_id, "controls": settings})
        self.started_runs.append(run["id"])
        return run["id"]

    def wait(self, run_id, limit=HARD_LIMIT_S + 120):
        """Wait for a job to finish. The limit only counts the time after the job starts."""
        began = None
        while True:
            details = self.need("/api/runs/" + run_id)
            state = details["status"]["state"]
            if state not in ACTIVE:
                return details
            if state == "running" and began is None:
                began = time.monotonic()
            if began is not None and time.monotonic() - began > limit:
                self.http("/api/runs/%s/cancel" % run_id, {})
                raise RuntimeError("Run %s took too long, so the test asked the lab to cancel it." % run_id)
            time.sleep(1)

    def wait_for(self, condition, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if condition():
                return True
            time.sleep(1)
        return False

    def make_split(self, body):
        made = self.need("/api/splits", body)
        self.started_runs.append(made["baseline_run"]["id"])
        return made

    def cancel_own_runs(self):
        for run_id in self.started_runs:
            try:
                if self.need("/api/runs/" + run_id)["status"]["state"] in ACTIVE:
                    self.http("/api/runs/%s/cancel" % run_id, {})
                    self.r.line("Asked the lab to cancel the test run " + run_id)
            except Exception as e:
                self.r.line("Couldn't check or cancel %s: %s" % (run_id, e))

    # -------------------------------------------------------------- safety
    def snapshot(self):
        """Read-only record of Docker and of the files outside automl_projects/."""
        repo = self.command(["git", "rev-parse", "--show-toplevel"]).strip()
        outside = ["--", ".", ":(exclude)automl_projects"]
        git = ["git", "-C", repo]
        state = hashlib.sha256()
        for args in (["rev-parse", "HEAD"], ["status", "--porcelain"] + outside,
                     ["diff", "HEAD", "--binary", "--no-ext-diff"] + outside):
            state.update(self.command(git + args).encode("utf-8"))
        files = self.command(git + ["ls-files", "-z", "--others", "--exclude-standard"] + outside).split("\0")
        for name in sorted(f for f in files if f):
            path = Path(repo) / name
            state.update(name.encode("utf-8"))
            if path.is_file():
                with open(str(path), "rb") as f:
                    for part in iter(lambda: f.read(1 << 20), b""):
                        state.update(part)
        containers = {}
        rows = self.command(["docker", "ps", "-a", "--no-trunc", "--format", "{{.ID}}\t{{.Names}}\t{{.State}}"])
        for row in rows.splitlines():
            container_id, name, status = row.split("\t")
            containers[container_id] = (name, status)
        health = {}
        for container_id, (name, status) in containers.items():
            if name.startswith("ai-studio") and status == "running":
                health[name] = self.command(["docker", "inspect", "--format",
                                             "{{if .State.Health}}{{.State.Health.Status}}{{else}}no check{{end}}",
                                             container_id]).strip()
        return {"files": state.hexdigest(), "containers": containers, "health": health,
                "images": set(self.command(["docker", "images", "-a", "-q", "--no-trunc"]).split()),
                "volumes": set(self.command(["docker", "volume", "ls", "-q"]).split())}

    def compare_snapshots(self, before):
        after = self.snapshot()
        for kind in ("images", "volumes", "containers"):
            lost = set(before[kind]) - set(after[kind])
            self.r.check(not lost, "no Docker %s are missing" % kind,
                         sorted(lost) or "%d before, %d after" % (len(before[kind]), len(after[kind])))
        same = before["files"] == after["files"]
        self.r.add("PASS" if same else "WARN", "files outside automl_projects/ are unchanged",
                   "" if same else "Something changed during the tests. Check whether it was your own edit.")
        changed = ["%s: %s -> %s" % (*old, after["containers"][key][1])
                   for key, old in before["containers"].items()
                   if key in after["containers"] and old[1] != after["containers"][key][1]]
        self.r.add("WARN" if changed else "PASS", "containers are in the same state as before", changed or "")
        if before["health"]:
            self.r.add("PASS" if before["health"] == after["health"] else "WARN",
                       "ai-studio's health is the same as before", after["health"])
        else:
            self.r.add("SKIP", "ai-studio's health", "ai-studio wasn't running. The tests didn't start it.")

    # ------------------------------------------------------- general tests
    def test_rules(self):
        for title, env, mode, variables in (
                ("shared rules", "server", "unit",
                 {"LAB_RUNS_DIR": "/tmp/lab-full-test-%s" % time.strftime("%Y%m%d%H%M%S")}),
                ("LLM plan rules", "agentic", "agent", None)):
            answer = self.safely(title, self.inside, env, mode, "", variables)
            for name, (ok, detail) in (answer or {}).items():
                self.r.check(ok, name, detail)

    def test_api(self):
        for path in ("/", "/static/lab.js", "/api/projects", "/api/datasets", "/api/splits", "/api/runs",
                     "/api/master-manual", "/api/selection-guide"):
            status, _ = self.http(path)
            self.r.check(status == 200, "GET " + path, status)
        projects = {p["id"]: p["lab"] for p in self.need("/api/projects")["projects"] if "id" in p}
        for library in LIBRARIES:
            if library in projects:
                self.r.check(projects[library]["status"] == "ready", library + " is ready", projects[library])
            for path in ("/api/libraries/%s/controls", "/api/project/%s/manual", "/api/project/%s/selection-process"):
                status, answer = self.http(path % library)
                ok = status == 200 and (not path.endswith("/controls") or bool(answer["schema"]))
                self.r.check(ok, "GET " + path % library, status)
        status, _ = self.http("/api/arbitrate-framework", {})
        self.r.check(status == 200, "the rule-based guide answers", status)

        run = {"library": "02_flaml", "split_id": "0" * 12, "controls": {}}
        for name, expected, args in (
                ("a request from another website is refused", 403,
                 {"path": "/api/runs", "body": run, "headers": {"Origin": "http://evil.example"}}),
                ("a cross-site request is refused", 403,
                 {"path": "/api/runs", "body": run, "headers": {"Sec-Fetch-Site": "cross-site"}}),
                ("an unknown host is refused", 400, {"path": "/api/runs", "headers": {"Host": "evil.example"}}),
                ("an invalid run ID is refused", 400, {"path": "/api/runs/not-an-id"}),
                ("an unknown run is refused", 400, {"path": "/api/runs/" + "0" * 12}),
                ("an unknown split is refused", 400, {"path": "/api/runs", "body": run}),
                ("an unknown library is refused", 404, {"path": "/api/runs", "body": dict(run, library="nope")}),
                ("an unknown dataset is refused", 400, {"path": "/api/datasets/preview?ref=synthetic:nope"})):
            status, answer = self.http(**args)
            self.r.check(status == expected, name, "%d %s" % (status, str(answer)[:120]))

        rows = "1,2\n" * 60
        for name, content in (("empty", b""), ("not UTF-8", b"a,b\n" + b"\xff\xfe,1\n" * 60),
                              ("repeated column name", ("a,a\n" + rows).encode()),
                              ("too few rows", b"a,b\n1,2\n"), ("only one column", b"a\n" + b"1\n" * 60),
                              ("missing column name", ("a,\n" + rows).encode()),
                              ("rows longer than the header", b"a,b\n" + b"1,2,3\n" * 60)):
            status, answer = self.http("/api/datasets/upload?name=bad.csv", raw=content)
            self.r.check(status == 400, "bad CSV refused: " + name, "%d %s" % (status, str(answer)[:120]))

    def test_container(self):
        container = self.command(["docker", "compose", "ps", "-q", "lab"]).strip()
        info = json.loads(self.command(["docker", "inspect", container]))[0]
        host = info["HostConfig"]
        self.r.check(not host.get("DeviceRequests") and not host.get("Devices"), "the container has no GPU access")
        self.r.check(host["NanoCpus"] == 3 * 10 ** 9 and host["Memory"] == 5 * 1024 ** 3, "3 CPUs and 5 GB limits",
                     "%s, %s" % (host["NanoCpus"], host["Memory"]))
        ports = [(p["HostIp"], p["HostPort"]) for items in (host["PortBindings"] or {}).values() for p in items]
        self.r.check(ports == [("127.0.0.1", "8600")], "only available on this PC", ports)
        networks = list(info["NetworkSettings"]["Networks"])
        self.r.check(not any("ai-studio" in n for n in networks), "not on ai-studio's network", networks)
        volumes = [m.get("Name") for m in info["Mounts"] if m.get("Type") == "volume"]
        self.r.check(not any("ai-studio" in (v or "") for v in volumes), "doesn't use ai-studio's volumes", volumes)
        user = info["Config"].get("User")
        self.r.check(user not in (None, "", "0", "root"), "doesn't run as root", user)
        found = self.inside("server", "processes")
        self.r.check(not found["gpu_devices"], "no GPU devices in the container", found["gpu_devices"])
        self.r.check(not found["processes"], "no leftover processes before the runs", found["processes"])

    def test_old_results(self):
        old = [".".join(("0", digits)) for digits in ("9142", "9312", "9412")]
        bad = []
        for path in sorted(ROOT.rglob("*")):
            parts = path.relative_to(ROOT).parts
            if parts[0] in ("runs", "tests") or "__pycache__" in parts or ".venv" in parts or \
                    path.suffix not in (".py", ".js", ".html"):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            bad += ["%s: %s" % ("/".join(parts), value) for value in old if value in text]
            if path.suffix == ".py":
                for node in ast.walk(ast.parse(text)):
                    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "exec":
                        bad.append("%s:%d: exec()" % ("/".join(parts), node.lineno))
                    if isinstance(node, ast.Dict):
                        for key, value in zip(node.keys, node.values):
                            if getattr(key, "value", None) == "latency_ms" and \
                                    isinstance(getattr(value, "value", None), (int, float)):
                                bad.append("%s:%d: fixed latency_ms" % ("/".join(parts), node.lineno))
        self.r.check(not bad, "no old fake results, fixed latency_ms or exec() in the code", bad or "")

        tree = ast.parse((ROOT / "automl_web_interface" / "app.py").read_text(encoding="utf-8"))
        routes = {}
        for node in ast.walk(tree):
            for decorator in getattr(node, "decorator_list", []):
                if isinstance(decorator, ast.Call) and decorator.args and \
                        isinstance(getattr(decorator.args[0], "value", None), str):
                    path = decorator.args[0].value
                    if path.endswith(("/train", "/predict")):
                        routes[path] = any(getattr(n, "value", None) == 410 for n in ast.walk(node))
        self.r.check(len(routes) >= 2 and all(routes.values()),
                     "8501's training and prediction routes use status 410 (source code only)", routes)

    # ---------------------------------------------------------------- data
    def make_csv(self, task):
        """Create the same test data each time, with missing values, special characters and an ID column."""
        rng = random.Random(2024)
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["customer_id", "x1", "x2", "x3", "città", "target"])
        for i in range(300):
            x1, x2, x3 = (rng.gauss(0, 1) for _ in range(3))
            group = rng.choice([SECRET + "_rouge", SECRET + "_été", "NA"])
            value = 2 * x1 - x2 + (1.0 if group.endswith("rouge") else 0.0) + rng.gauss(0, 0.5)
            if task == "regression":
                target = round(value * 10, 5)
            elif task == "binary":
                target = "yes" if value > 0 else "no"
            else:
                target = "low" if value < -1 else "high" if value > 1 else "mid"
            writer.writerow(["C%05d" % i, "%.9f" % x1, "" if i % 17 == 0 else "%.6f" % x2, "%.6f" % x3,
                             "" if i % 23 == 0 else group, target])
        return out.getvalue().encode("utf-8")

    def test_data(self, task):
        uploaded = self.need("/api/datasets/upload?name=full_test_%s.csv" % task, raw=self.make_csv(task))
        preview = self.need("/api/datasets/preview?ref=" + urllib.parse.quote(uploaded["ref"]))
        columns = {c["name"]: c for c in preview["columns"]}
        self.r.check(columns["customer_id"]["likely_id"], task + ": the ID column is detected")
        self.r.check(columns["target"]["suggested_task"] == task, task + ": the right task is suggested",
                     columns["target"]["suggested_task"])
        body = {"dataset": uploaded["ref"], "target": "target", "task": task, "drop": ["customer_id"]}
        made = self.make_split(body)
        split = made["split"]
        self.splits[task], self.baselines[split["id"]] = split, made["baseline_run"]["id"]

        again = self.make_split(body)
        self.r.check(again["split"]["id"] == split["id"], task + ": the same choices give the same split")
        self.r.check(again["baseline_run"]["id"] == made["baseline_run"]["id"],
                     task + ": the baseline isn't started twice")
        other = self.make_split(dict(body, seed=7))
        self.r.check(other["split"]["id"] != split["id"], task + ": another seed gives another split")

        rows = {}
        for part in ("train", "test"):
            path = RUNS / "_splits" / split["id"] / (part + ".csv")
            content = path.read_bytes()
            self.r.check(hashlib.sha256(content).hexdigest() == split["hashes"][part],
                         "%s: the %s file matches its hash" % (task, part))
            rows[part] = [row["x1"] for row in csv.DictReader(io.StringIO(content.decode("utf-8"), newline=""))]
        self.r.check(not set(rows["train"]) & set(rows["test"]) and len(rows["train"] + rows["test"]) == 300,
                     task + ": no shared or lost rows", {k: len(v) for k, v in rows.items()})
        status, answer = self.http("/api/splits", dict(body, target="nope"))
        self.r.check(status == 400, task + ": an unknown target is refused", answer)

        baseline = self.finish_run(self.baselines[split["id"]], "baseline " + task)
        if baseline:
            self.safely("baseline " + task + " reload", self.check_reload, baseline, "server", "baseline " + task)
        self.wait(other["baseline_run"]["id"])

    # ---------------------------------------------------------------- runs
    def finish_run(self, run_id, label):
        details = self.wait(run_id)
        state = details["status"]["state"]
        self.r.check(state == "succeeded", label + ": run succeeded",
                     "run %s, %s, %s" % (run_id, state, details["status"]["error"] or "no error"))
        if state != "succeeded":
            self.r.check(details["result"] is None and not (RUNS / run_id / "result.json").exists(),
                         label + ": a failed run has no scores")
            if details["error"]:
                self.r.block("error.json", details["error"].get("traceback", details["error"]))
            path = RUNS / run_id / "output.log"
            if path.exists():
                self.r.block("output.log", path.read_text(encoding="utf-8", errors="replace"))
            return None
        result = details["result"]
        self.r.line("       scores %s | training %.1f s | versions %s" % (
            {k: round(v, 4) for k, v in result["test_scores"].items()}, result["timing"]["fit_seconds"],
            result["environment"]["packages"]))
        self.r.check(result["environment"]["device"] == "cpu", label + ": the device is CPU")
        self.r.check(all(math.isfinite(v) for v in result["test_scores"].values()), label + ": scores are valid")
        self.r.check(bool(result["explanation"]["features"]), label + ": permutation importance was measured")
        self.safely(label + " events", self.check_events, run_id, label)
        return details

    def check_events(self, run_id, label):
        folder = RUNS / run_id
        events = [json.loads(line) for line in
                  (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        problems = []
        for i, event in enumerate(events, 1):
            if event["n"] != i:
                problems.append("event %s should be number %d" % (event["n"], i))
            if event["source"] not in ("library", "measured", "derived"):
                problems.append("%d: unknown source" % i)
            if event["source"] == "library" and not event["evidence"]:
                problems.append("%d: no evidence" % i)
            if event["source"] == "derived" and not event["rule"]:
                problems.append("%d: no rule" % i)
            if event["evidence"] and not (folder / event["evidence"]).is_file():
                problems.append("%d: %s doesn't exist" % (i, event["evidence"]))
        self.r.check(events and not problems, label + ": events have valid labels, rules and evidence files",
                     problems or "%d events" % len(events))
        order = [e["message"] for e in events]
        steps = ("Training finished", "Model saved", "Scored the model on the test data")
        positions = [order.index(s) if s in order else -1 for s in steps]
        self.r.check(-1 not in positions and positions == sorted(positions),
                     label + ": the model was saved before the test scores", positions)

    def close(self, a, b):
        if a is None or b is None:
            return a is None and b is None
        return abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))

    def check_reload(self, details, env, label):
        run_id, saved = details["status"]["id"], details["result"]["test_scores"]
        threads = str(details["config"]["controls"].get("threads", 2))
        again = self.inside(env, "reload", run_id, {name: threads for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT")})
        gaps = {k: abs(saved[k] - again["scores"][k]) for k in saved}
        self.r.check(all(self.close(saved[k], again["scores"][k]) for k in saved),
                     label + ": the reloaded model gets the same test scores",
                     "largest difference %.3g" % max(gaps.values()))
        self.r.check(all(self.close(saved[k], v) for k, v in again["own"].items()),
                     label + ": a separate formula gives the same score", again["own"])

        answer = self.need("/api/runs/%s/predict" % run_id, {"inputs": again["row"]})
        split = self.need("/api/splits/" + details["result"]["split_id"])
        if split["task"] == "regression":
            values = [answer["prediction"]]
        else:
            values = [answer["probabilities"][c] for c in split["classes"]]
            self.r.check(abs(sum(values) - 1) < 1e-3, label + ": probabilities add up to 1", sum(values))
        self.r.check(len(values) == len(again["one"]) and all(map(self.close, values, again["one"])),
                     label + ": two new processes give the same prediction", "%s / %s" % (values, again["one"]))
        self.r.check(len(answer["what_if"]["changes"]) == len(split["features"]),
                     label + ": the what-if check covers each feature",
                     "startup %s ms, prediction %s ms" % (answer["startup_ms"], answer["predict_ms"]))
        return again["row"]

    def check_settings(self, run_id, library, sent, expected, label):
        folder = RUNS / run_id
        controls = json.loads((folder / "config.json").read_text(encoding="utf-8"))["controls"]
        wrong = {k: controls.get(k) for k, v in sent.items() if controls.get(k) != v}
        self.r.check(not wrong, label + ": the run kept the settings we sent", wrong or "")
        name = LIBRARIES[library][1]
        if name:
            saved = json.loads((folder / name).read_text(encoding="utf-8"))
            wrong = {}
            for path, value in expected.items():
                actual = saved
                for key in path.split("."):
                    actual = actual.get(key) if isinstance(actual, dict) else None
                if actual != value:
                    wrong[path] = {"expected": value, "found": actual}
            self.r.check(not wrong, label + ": the library's settings file has the expected values",
                         wrong or expected)
        else:
            calls = self.json_lines(folder / "llm_calls.jsonl")
            text = "at most %d candidates per round" % sent["candidates_per_round"]
            self.r.check(text in calls[0]["messages"][0]["content"], label + ": the LLM got the candidate limit")
            rounds = {c["round"] for c in calls}
            self.r.check(rounds == set(range(1, sent["rounds"] + 1)), label + ": the LLM got the right rounds",
                         sorted(rounds))

    @staticmethod
    def json_lines(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def check_table(self, trace_rows, path, id_name, score_name, label):
        with open(str(path), encoding="utf-8", newline="") as f:
            raw = list(csv.DictReader(f))

        def number(value):
            if value in (None, ""):
                return None
            value = float(value)
            return value if math.isfinite(value) else None

        same = bool(raw) and len(raw) == len(trace_rows) and all(
            str(a[id_name]) == str(b[id_name]) and self.close(number(a[score_name]), number(b[score_name]))
            for a, b in zip(raw, trace_rows))
        self.r.check(same, "%s: the trace matches %s" % (label, path.name),
                     "%d raw rows, %d in the trace" % (len(raw), len(trace_rows)))
        return raw

    def check_trace(self, details, library, task, label):
        folder, trace = RUNS / details["status"]["id"], details["trace"]
        trials, chosen = trace["trials"], trace.get("chosen_trial")
        if library == "01_autogluon":
            raw = self.check_table(trials, folder / "leaderboard.csv", "model", "score_val", label)
            self.r.check(chosen in [r["model"] for r in raw], label + ": the chosen model is in the raw file", chosen)
        elif library == "02_flaml":
            lines = self.json_lines(folder / "flaml_search.log")
            raw = [x for x in lines if "record_id" in x]
            final = [x["curr_best_record_id"] for x in lines if "curr_best_record_id" in x]
            same = len(raw) == len(trials) and all(
                a["record_id"] == b["id"] and a["learner"] == b["model"] and a["config"] == b["settings"] and
                self.close(a["validation_loss"] if math.isfinite(a["validation_loss"]) else None,
                           b["validation_loss"]) for a, b in zip(raw, trials))
            self.r.check(raw and same, label + ": the trace matches FLAML's log", "%d trials" % len(raw))
            self.r.check(final and final[-1] == chosen, label + ": the chosen trial matches FLAML's log", chosen)
            allowed = set(details["config"]["controls"]["estimators"])
            used = {x["learner"] for x in raw}
            self.r.check(used <= allowed, label + ": only the selected models were tried", sorted(used))
        elif library == "03_h2o_automl":
            column = {"binary": "auc", "multiclass": "logloss", "regression": "rmse"}[task]
            raw = self.check_table(trials, folder / "leaderboard.csv", "model_id", column, label)
            self.r.check(raw and raw[0]["model_id"] == chosen, label + ": the leader is first in the raw file", chosen)
        elif library == "04_pycaret":
            column = {"binary": "AUC", "multiclass": "Accuracy", "regression": "RMSE"}[task]
            self.check_table(trials, folder / "comparison.csv", "model_id", column, label)
            if details["config"]["controls"]["tuning_trials"]:
                self.check_table(trace["tuning"], folder / "tuning.csv", "fold", column, label + " tuning")
        elif library == "05_tpot":
            raw = self.check_table(trials, folder / "evaluated_pipelines.csv", "id", "cv_score", label)
            counts = {}
            for row in raw:
                if row.get("generation"):
                    number = int(float(row["generation"]))
                    counts[number] = counts.get(number, 0) + 1
            found = {g["generation"]: g["pipelines"] for g in trace["generations"]}
            self.r.check(counts and counts == found, label + ": generation counts match the raw file", found)
        elif library == "06_autosklearn":
            raw = self.check_table(trials, folder / "trials.csv", "id", "validation_score", label)
            good = sum(row["status"].startswith("Success") for row in raw)
            self.r.check(good > 0, label + ": at least one trial succeeded", "%d of %d" % (good, len(raw)))
            self.check_table(trace["leaderboard"], folder / "leaderboard.csv", "model_id", "cost", label)
        elif library == "07_tabpfn":
            events = [e["data"] for e in self.json_lines(folder / "events.jsonl") if e["phase"] == "context"]
            measured = details["config"]["controls"]["measure_context"]
            self.r.check(trials == [] and events == trace["context_sizes"] and bool(events) == measured,
                         label + ": no invented trials, and the context sizes match the events",
                         "%d sizes" % len(events))
        elif library == "08_agentic_automl":
            self.check_agentic(details, folder, label)

    def check_agentic(self, details, folder, label):
        trace = details["trace"]
        calls = self.json_lines(folder / "llm_calls.jsonl")
        valid = {c["round"]: json.loads(c["reply"]) for c in calls if c["problem"] is None}
        missing = [t["id"] for t in trace["trials"] if not any(
            c["model"] == t["model"] and c["params"] == t["settings"] and c["reason"] == t["llm_reason"]
            for c in valid.get(t["round"], {}).get("candidates", []))]
        self.r.check(trace["trials"] and not missing, label + ": each trial comes from a saved valid plan",
                     missing or "%d trials, %d LLM replies" % (len(trace["trials"]), len(calls)))
        scored = [t for t in trace["trials"] if t["cv_score"] is not None]
        best = max(scored, key=lambda t: t["cv_score"])  # the first one wins a tie, as in the adapter
        self.r.check(best["id"] == trace["chosen_trial"], label + ": the best validation score was chosen",
                     trace["chosen_trial"])
        prompts = json.dumps([c["messages"] for c in calls], ensure_ascii=False)
        self.r.check(SECRET not in prompts, label + ": the LLM didn't get the test data's private text values")
        try:
            _, answer = self.http("/api/ps", base=OLLAMA)
            name = details["config"]["controls"]["llm"]
            loaded = [m for m in answer["models"] if m["name"] == name]
            full = bool(loaded) and loaded[0]["size"] > 0 and loaded[0]["size_vram"] == loaded[0]["size"]
            self.r.add("PASS" if full else "WARN", label + ": the LLM is entirely on the GPU",
                       [(m["size"], m["size_vram"]) for m in loaded] or "not loaded when checked")
        except Exception as e:
            self.r.add("WARN", label + ": couldn't check the LLM's GPU use", e)

    def one_run(self, library, split, group, label):
        env, _, first, second = LIBRARIES[library]
        sent, expected = first if group == "A" else second
        settings = dict(sent, hard_timeout_s=HARD_LIMIT_S)
        run_id = self.start(library, split["id"], settings)
        details = self.finish_run(run_id, label)
        if not details:
            return
        task = split["task"]
        self.safely(label + " settings", self.check_settings, run_id, library, settings, expected, label)
        self.safely(label + " trace", self.check_trace, details, library, task, label)
        row = self.safely(label + " reload", self.check_reload, details, env, label)
        if row and group == "A":
            blank = dict(row, x2=None)
            blank["città"] = ""
            status, answer = self.http("/api/runs/%s/predict" % run_id, {"inputs": blank})
            self.r.check(status == 200, label + ": missing values work in a prediction", str(answer)[:160])
            status, answer = self.http("/api/runs/%s/predict" % run_id, {"inputs": {"wrong": 1}})
            self.r.check(status == 400, label + ": wrong prediction columns are refused", str(answer)[:160])
        baseline = self.baselines.get(split["id"])
        if baseline:
            status, answer = self.http("/api/compare?ids=%s,%s" % (run_id, baseline))
            ok = status == 200 and answer["primary_metric"] == METRIC[task] and len(answer["runs"]) == 2
            if ok:
                scores = [r["test_scores"][METRIC[task]] for r in answer["runs"]]
                ok = scores == sorted(scores, reverse=answer["higher_is_better"])
            self.r.check(ok, label + ": can be compared with the baseline", status)

    def test_library(self, library):
        for task in TASKS:
            if task in self.splits:
                self.safely("%s CSV %s" % (library, task), self.one_run, library, self.splits[task], "A",
                            "%s CSV %s" % (library, task))
            else:
                self.r.add("SKIP", "%s CSV %s" % (library, task), "Its split couldn't be created.")
        self.safely(library + " own dataset", self.own_dataset, library)
        found = self.inside("server", "processes")
        self.r.check(not found["processes"], library + ": no leftover processes", found["processes"])

    def own_dataset(self, library):
        data = self.need("/api/datasets/preview?ref=synthetic:%s&rows=300" % library)
        columns = {c["name"]: c for c in data["columns"]}
        task = columns[data["target"]]["suggested_task"]
        made = self.make_split({"dataset": data["ref"], "target": data["target"], "task": task, "rows": 300,
                                "drop": [c["name"] for c in data["columns"] if c["likely_id"]]})
        self.baselines[made["split"]["id"]] = made["baseline_run"]["id"]
        self.finish_run(made["baseline_run"]["id"], "baseline for %s's dataset" % library)
        self.one_run(library, made["split"], "B", "%s synthetic %s" % (library, task))

    # ------------------------------------------------------------ failures
    def stopped(self, run_id, state, label):
        details = self.wait(run_id)
        self.r.check(details["status"]["state"] == state, "%s: the state is %s" % (label, state),
                     "%s, %s" % (details["status"]["state"], details["status"]["error"]))
        self.r.check(details["result"] is None and not (RUNS / run_id / "result.json").exists(),
                     label + ": there are no scores")
        found = self.inside("server", "processes")
        self.r.check(not found["processes"], label + ": no leftover processes", found["processes"])
        return details

    def training_started(self, run_id):
        events = self.need("/api/runs/%s/events" % run_id)["events"]
        return any(e["message"] == "Training started" for e in events)

    def test_cancel(self):
        split = self.splits["binary"]["id"]
        run = self.start("02_flaml", split, {"time_limit_s": 120})
        waiting = self.start("02_flaml", split, {"time_limit_s": 5})
        self.r.check(self.wait_for(lambda: self.training_started(run), 60), "FLAML started before the cancel test")
        self.r.check(self.need("/api/runs/" + waiting)["status"]["state"] == "queued",
                     "a second run waits in the queue")
        status, answer = self.http("/api/runs/%s/predict" % self.baselines[split], {"inputs": {}})
        self.r.check(status == 400 and "busy" in str(answer), "predictions are refused during training", answer)
        self.need("/api/runs/%s/cancel" % waiting, {})
        self.r.check(self.need("/api/runs/" + waiting)["status"]["state"] == "cancelled",
                     "a queued run can be cancelled")
        self.need("/api/runs/%s/cancel" % run, {})
        self.stopped(run, "cancelled", "cancel FLAML")
        status, answer = self.http("/api/runs/%s/cancel" % run, {})
        self.r.check(status == 400, "a finished run can't be cancelled", answer)

    def test_cancel_java(self):
        run = self.start("03_h2o_automl", self.splits["binary"]["id"], {"time_limit_s": 120, "max_models": 0})
        started = self.wait_for(lambda: any(
            "java" in p.lower() for p in self.inside("server", "processes")["processes"]), 90)
        self.r.check(started, "H2O's Java process started before the cancel test")
        self.need("/api/runs/%s/cancel" % run, {})
        self.stopped(run, "cancelled", "cancel H2O")

    def test_timeout(self):
        run = self.start("02_flaml", self.splits["binary"]["id"], {"time_limit_s": 120, "hard_timeout_s": 30})
        self.stopped(run, "timed_out", "hard limit")

    def test_failed_run(self):
        run = self.start("01_autogluon", self.splits["binary"]["id"], {"stack_levels": 1, "bag_folds": 0})
        details = self.stopped(run, "failed", "failed run")
        self.r.check("Stacking needs bagging" in (details["status"]["error"] or ""),
                     "failed run: the real error is shown", details["status"]["error"])
        status, answer = self.http("/api/compare?ids=%s,%s" % (run, self.baselines[self.splits["binary"]["id"]]))
        self.r.check(status == 400, "a failed run can't be compared", answer)
        status, answer = self.http("/api/runs/%s/predict" % run, {"inputs": {}})
        self.r.check(status == 400, "a failed run can't make predictions", answer)

    def test_refused_requests(self):
        binary, regression = self.splits["binary"]["id"], self.splits["regression"]["id"]
        status, answer = self.http("/api/compare?ids=%s,%s" % (self.baselines[binary], self.baselines[regression]))
        self.r.check(status == 400, "different splits can't be compared", answer)
        status, answer = self.http("/api/runs", {"library": "02_flaml", "split_id": binary,
                                                  "controls": {"time_limit_s": 1}})
        self.r.check(status == 400, "a setting outside its limits is refused", answer)
        for name in ("..%2Fstatus.json", "model", "missing.txt"):
            status, _ = self.http("/api/runs/%s/files/%s" % (self.baselines[binary], name))
            self.r.check(status == 404, "file refused: " + name, status)

    # ----------------------------------------------------------------- all
    def run_all(self):
        self.r.section("General tests")
        for name, action in (("rules", self.test_rules), ("API", self.test_api),
                             ("container", self.test_container), ("old results", self.test_old_results)):
            self.safely(name, action)
        self.r.section("Data, splits and baseline")
        for task in TASKS:
            self.safely("data " + task, self.test_data, task)
        self.r.section("Cancelling, time limits and errors")
        for name, action in (("refused requests", self.test_refused_requests), ("cancel", self.test_cancel),
                             ("cancel H2O", self.test_cancel_java), ("hard limit", self.test_timeout),
                             ("failed run", self.test_failed_run)):
            self.safely(name, action)
            self.cancel_own_runs()  # if a test crashed, don't let its job delay the next test
        for library in self.libraries:
            self.r.section(library)
            self.safely(library, self.test_library, library)
        for library in LIBRARIES:
            if library not in self.libraries:
                self.r.section(library)
                self.r.add("SKIP", library, "Not included in --only")


def main():
    parser = argparse.ArgumentParser(description="Test the whole lab and save one log file.")
    parser.add_argument("--only", help="libraries to test, separated by commas, such as 02_flaml,05_tpot")
    parser.add_argument("--inside", choices=["reload", "processes", "unit", "agent"], help=argparse.SUPPRESS)
    parser.add_argument("--value", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        run_inside(args.inside, args.value)
        return 0

    libraries = args.only.split(",") if args.only else list(LIBRARIES)
    unknown = [name for name in libraries if name not in LIBRARIES]
    if unknown:
        parser.error("Unknown libraries: %s. Choose from: %s" % (", ".join(unknown), ", ".join(LIBRARIES)))
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")

    report = Report()
    tests = Tests(report, libraries)
    began = time.monotonic()
    before, finished = None, False
    report.line("Log file: %s" % report.path)
    report.line("Libraries: %s" % ", ".join(libraries))
    try:
        report.section("Checks before starting")
        try:
            active = [r["id"] for r in tests.need("/api/runs")["runs"] if r["state"] in ACTIVE]
        except (OSError, RuntimeError) as e:
            raise RuntimeError("Can't use the lab (%s). If it's stopped, run 'docker compose start' in "
                               "automl_projects, then try again." % e)
        if active:
            raise RuntimeError("The lab is busy with %s. Wait for it to finish, then try again." % active)
        free = shutil.disk_usage(str(RUNS)).free / 1024 ** 3
        if free < 5:
            raise RuntimeError("Only %.1f GB is free on the drive with runs/. At least 5 GB is needed." % free)
        report.add("PASS", "the lab is ready", "%.1f GB free on the drive with runs/" % free)
        before = tests.snapshot()
        report.add("PASS", "saved the Docker and file state for the final comparison")
        tests.run_all()
        finished = True
    except KeyboardInterrupt:
        report.add("WARN", "stopped with Ctrl+C")
    except Exception as e:
        report.add("FAIL", "the tests stopped early", e)
        report.block("traceback", traceback.format_exc())
    finally:
        try:
            tests.cancel_own_runs()
            if before is not None:
                report.section("Final safety check")
                tests.safely("final safety check", tests.compare_snapshots, before)
        except KeyboardInterrupt:
            finished = False
            report.add("WARN", "the final checks were stopped with Ctrl+C")
        passed = report.summary(finished, time.monotonic() - began)
        print("\nLog file: %s" % report.path)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
