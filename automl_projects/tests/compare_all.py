"""Compare all 8 libraries and the baseline fairly, using real runs. Saves one log.

    python tests/compare_all.py                  start, or continue where it stopped
    python tests/compare_all.py --plan           show the plan and check the settings, without starting anything
    python tests/compare_all.py --retry-failed   continue, and try failed or timed-out runs again

3 datasets (one for each task) x 3 seeds x 8 libraries = 72 runs, plus 9 baselines.
The lab and Ollama must be running, with no other active jobs. Don't use the lab during the runs.

Ctrl+C stops the script and cancels the current run. Run the same command again to continue:
finished runs are kept, and cancelled or interrupted runs start again. If the settings, the code
or the lab's Docker image have changed, a new comparison starts, so results are never mixed.

Log:      runs/_test_logs/compare_<date>.log     (each log lists all the results so far)
Progress: runs/_test_logs/compare_state_<id>.json
Nothing is deleted. All the settings are fixed in this file before any scores are seen. Don't
change them to improve the test scores, because the comparison would no longer be fair.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import shutil
import statistics
import sys
import time
import traceback
import urllib.parse

sys.dont_write_bytecode = True

from full_test import ACTIVE, METRIC, OLLAMA, ROOT, RUNS, Report, Tests  # noqa: E402

sys.path.insert(0, str(ROOT))
from lab.contracts import LabError, load_controls, read_json, validate_controls, write_json  # noqa: E402

VERSION = 1
ROWS = 2500  # 2,000 for training and 500 for testing
TEST_SIZE = 0.2
SEEDS = (42, 7, 123)
BUDGET_S = 120
THREADS = 2
HARD_LIMIT_S = 1800
MIN_TPOT_PIPELINES = 30
LLM = "qwen3.5:4b"
FINAL = ("succeeded", "failed", "timed_out")  # cancelled and interrupted runs start again

# name -> (task, dataset). None means that this script creates the CSV.
DATASETS = {
    "attrition": ("binary", "synthetic:03_h2o_automl"),
    "nonlinear": ("multiclass", None),
    "customer_value": ("regression", "synthetic:08_agentic_automl"),
}

# The time limit, threads, seed and hard limit are added by settings_for().
SETTINGS = {
    "01_autogluon": {},
    "02_flaml": {},
    "03_h2o_automl": {"max_models": 0},  # 0 = only the time limit stops the search
    "04_pycaret": {},
    "05_tpot": {"generations": 50, "population_size": 10},  # the time limit should stop it first
    "06_autosklearn": {},
    "07_tabpfn": {"context_rows": 1000, "measure_context": False},
    "08_agentic_automl": {"rounds": 5, "candidates_per_round": 3, "llm": LLM},
}

NOTES = [
    "Same for every library: data splits, test rows, seeds, scoring and %d threads (for Auto-sklearn, this "
    "means %d parallel jobs)." % (THREADS, THREADS),
    "The time limit is %d s, but each library uses it differently, so compare the real training times. "
    "PyCaret's limit only covers comparing models; tuning and final training are extra. Agentic's limit "
    "includes LLM time and only stops new work. TabPFN has no time limit because it doesn't search." % BUDGET_S,
    "TabPFN uses at most 1,000 of the 2,000 training rows (the lab's CPU limit), and 1 estimator.",
    "Other settings use the lab's defaults, so each library keeps its own models and validation method. "
    "Other settings could change the results.",
    "For the 3-class task, the main score is log loss, but PyCaret chooses its model by accuracy.",
    "AutoGluon has no seed setting in the lab. With a time limit, other libraries can also give different "
    "results with the same seed.",
    "For the two built-in datasets, a new seed creates new data and a new split. For the nonlinear dataset, "
    "it only creates a new split of the same rows, so its test sets can share rows.",
    "Agentic's LLM can use the GPU. All model training uses the CPU.",
    "Standard deviations come from only 3 seeds, so they're rough. Small differences may be due to chance.",
    "There are only 3 artificial datasets, so this can't show which library is best in general. It's one "
    "part of the use / borrow / skip decision, along with setup, maintenance and how much we can see inside.",
]


def settings_for(library, task, seed):
    """The complete, checked settings. Raises LabError if any setting isn't valid."""
    schema = load_controls(library)
    if task not in schema["tasks"]:
        raise LabError("%s doesn't support %s." % (library, task))
    names = {c["name"] for c in schema["controls"]}
    shared = {"time_limit_s": BUDGET_S, "threads": THREADS, "seed": seed, "hard_timeout_s": HARD_LIMIT_S}
    values = {k: v for k, v in shared.items() if k in names}
    values.update(SETTINGS[library])
    if library == "08_agentic_automl":
        models = next(c for c in schema["controls"] if c["name"] == "models")
        values["models"] = [m for m in models["options"]
                            if task in models.get("option_tasks", {}).get(m, [task])]
    return validate_controls(schema, values, task)


def make_plan():
    """One full round of datasets and libraries for each seed. The library order changes each time."""
    plan, libraries = [], list(SETTINGS)
    for s, seed in enumerate(SEEDS):
        for d, (dataset, (task, _)) in enumerate(DATASETS.items()):
            shift = (s * len(DATASETS) + d) % len(libraries)
            for library in libraries[shift:] + libraries[:shift]:
                plan.append({"key": "%s|%d|%s" % (dataset, seed, library), "dataset": dataset, "seed": seed,
                             "library": library, "task": task, "settings": settings_for(library, task, seed)})
    return plan


def nonlinear_csv():
    """Create the same 3-class data each time, with a pattern that isn't a straight line."""
    rng = random.Random(2025)
    rows = []
    for _ in range(ROWS):
        x = [rng.gauss(0, 1) for _ in range(6)]  # x5 and x6 aren't used in the formula
        group = rng.choice(["A", "B", "C"])
        value = (1.5 * x[0] * x[1] + math.sin(2 * x[2]) + (x[3] if group == "B" else -0.5 * x[3])
                 + rng.gauss(0, 0.4))
        rows.append((x, group, value))
    ordered = sorted(row[2] for row in rows)
    low, high = ordered[len(rows) // 3], ordered[2 * len(rows) // 3]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["x1", "x2", "x3", "x4", "x5", "x6", "group", "target"])
    for x, group, value in rows:
        writer.writerow(["%.6f" % v for v in x] + [group, "low" if value < low else "high" if value >= high
                                                   else "mid"])
    return out.getvalue().encode("utf-8")


def mean_std(values):
    if not values:
        return "-"
    if len(values) == 1:
        return "%.4f (1 run)" % values[0]
    return "%.4f +/- %.4f" % (statistics.mean(values), statistics.stdev(values))


class CompareReport(Report):
    def __init__(self):
        folder = RUNS / "_test_logs"
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / time.strftime("compare_%Y%m%d_%H%M%S.log")
        self.file = open(str(self.path), "w", encoding="utf-8")
        self.section_name = "start"
        self.results = []

    def summary(self, finished, seconds, records=(), total=0):
        self.section("SUMMARY")
        runs = [r for r in records if r["library"] != "baseline"]
        good = sum(r["state"] == "succeeded" for r in runs)
        baselines = [r for r in records if r["library"] == "baseline"]
        good_baselines = sum(r["state"] == "succeeded" for r in baselines)
        self.line("Script time this session: %.1f minutes" % (seconds / 60))
        self.line("Results: %d of %d library runs have finished (%d succeeded, %d failed or timed out)" % (
            len(runs), total, good, len(runs) - good))
        self.line("Baselines: %d of %d succeeded" % (good_baselines, len(DATASETS) * len(SEEDS)))
        if not finished:
            self.line("PARTIAL RESULTS: don't compare libraries yet. Run the same command again to continue.")
        self.line("All runs (scores | training s | test prediction s | model MB | trials | final model | run):")
        for r in records:
            name = "%s, seed %d, %s" % (r["dataset"], r["seed"], r["library"])
            if r["state"] == "succeeded":
                self.line("  %s | %s | %.1f | %.2f | %.1f | %d | %s | %s" % (
                    name, ", ".join("%s %.4f" % s for s in r["scores"].items()), r["fit"], r["predict"],
                    r["mb"], r["trials"], r["model"], r["run"]))
            else:
                self.line("  %s | NO SCORES: %s, %s | %s" % (name, r["state"], r["error"], r["run"]))
        for dataset, (task, _) in DATASETS.items():
            self.table(dataset, task, [r for r in records if r["dataset"] == dataset])
        for status in ("FAIL", "WARN"):
            found = [r for r in self.results if r[1] == status]
            self.line("%s: %d" % (status, len(found)))
            for section, _, name, detail in found:
                self.line("  - [%s] %s | %s" % (section, name, detail[:300]))
        self.line("How to read the results:")
        for note in NOTES:
            self.line("  - " + note)
        problems = any(r[1] == "FAIL" for r in self.results) or good < len(runs) or \
            good_baselines < len(DATASETS) * len(SEEDS)
        self.line("COMPARISON: " + ("INCOMPLETE" if not finished else
                                    "FINISHED WITH PROBLEMS" if problems else "FINISHED"))
        self.file.close()
        return finished and not problems

    def table(self, dataset, task, records):
        metric = METRIC[task]
        higher = task == "binary"
        good = {(r["seed"], r["library"]): r for r in records if r["state"] == "succeeded"}
        names = ["baseline"] + list(SETTINGS)
        # Ranks only use seeds where every library and the baseline succeeded.
        full = [s for s in SEEDS if all((s, n) in good for n in names)]
        ranks = {n: [] for n in names}
        for seed in full:
            scores = {n: good[seed, n]["scores"][metric] for n in names}
            for n in names:
                better = sum((v > scores[n]) if higher else (v < scores[n]) for v in scores.values())
                ties = sum(v == scores[n] for v in scores.values())
                ranks[n].append(1 + better + (ties - 1) / 2)  # ties share the average rank
        self.line("--- %s (%s) | main score: %s, %s is better | ranks use %d of %d seeds ---" % (
            dataset, task, metric, "higher" if higher else "lower", len(full), len(SEEDS)))
        self.line("  library | succeeded | mean +/- std | improvement over baseline, same seeds (+ is better) | "
                  "beat baseline | mean rank | mean training s | mean test prediction s | mean model MB")
        for n in names:
            mine = [good[s, n] for s in SEEDS if (s, n) in good]
            pairs = [(good[s, n]["scores"][metric], good[s, "baseline"]["scores"][metric])
                     for s in SEEDS if (s, n) in good and (s, "baseline") in good]
            gains = [(a - b) if higher else (b - a) for a, b in pairs]
            average = {k: statistics.mean(r[k] for r in mine) if mine else None for k in ("fit", "predict", "mb")}
            self.line("  %s | %d of %d | %s | %s | %s | %s | %s" % (
                n, len(mine), len(SEEDS), mean_std([r["scores"][metric] for r in mine]),
                "-" if n == "baseline" else mean_std(gains),
                "-" if n == "baseline" else "%d of %d" % (sum(g > 0 for g in gains), len(gains)),
                "%.2f" % statistics.mean(ranks[n]) if ranks[n] else "-",
                " | ".join("-" if v is None else "%.2f" % v for v in average.values())))
            if mine:
                self.line("      all scores: " + ", ".join("%s %s" % (
                    k, mean_std([r["scores"][k] for r in mine])) for k in mine[0]["scores"]))


class Comparison(Tests):
    def __init__(self, report, plan):
        super().__init__(report, [])
        self.plan, self.records = plan, []
        self.state, self.state_path = None, None
        self.made = {}

    def fingerprint(self):
        """Identify the settings, code and Docker image. If any of them change, a new comparison starts."""
        h = hashlib.sha256(json.dumps([VERSION, ROWS, TEST_SIZE, SEEDS, DATASETS, self.plan],
                                      sort_keys=True).encode("utf-8"))
        h.update(nonlinear_csv())
        files = list((ROOT / "lab").rglob("*.py")) + list((ROOT / "lab").rglob("*.json"))
        for pattern in ("adapter.py", "controls.json", "dataset.py", "agent_system.py"):
            files += ROOT.glob("0*_project/" + pattern)
        for path in sorted(files):
            h.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
            h.update(path.read_bytes())
        container = self.command(["docker", "compose", "ps", "-q", "lab"]).strip()
        h.update(self.command(["docker", "inspect", "--format", "{{.Image}}", container]).strip().encode("utf-8"))
        return h.hexdigest()[:12]

    def open_state(self):
        key = self.fingerprint()
        self.state_path = RUNS / "_test_logs" / ("compare_state_%s.json" % key)
        self.state = read_json(self.state_path) if self.state_path.exists() else {"id": key, "runs": {}}
        self.r.line("Comparison %s: %d of %d runs already started. Progress file: %s" % (
            key, len(self.state["runs"]), len(self.plan), self.state_path.name))

    def check_ready(self, retry):
        try:
            runs = {r["id"]: r for r in self.need("/api/runs")["runs"]}
            projects = {p["id"]: p["lab"]["status"] for p in self.need("/api/projects")["projects"]}
        except (OSError, RuntimeError) as e:
            raise RuntimeError("Can't use the lab (%s). If it's stopped, run 'docker compose start' in "
                               "automl_projects, then try again." % e)
        missing = [n for n in SETTINGS if projects.get(n) != "ready"]
        if missing:
            raise RuntimeError("These libraries aren't ready: %s" % missing)
        self.open_state()
        ours = set(self.state["runs"].values())
        others = [i for i, r in runs.items() if r["state"] in ACTIVE and i not in ours]
        if others:
            raise RuntimeError("The lab is busy with %s. Wait for it to finish, then try again." % others)
        free = shutil.disk_usage(str(RUNS)).free / 1024 ** 3
        if free < 10:
            raise RuntimeError("Only %.1f GB is free on the drive with runs/. At least 10 GB is needed." % free)

        def needs_ollama(item):
            saved = runs.get(self.state["runs"].get(item["key"]))
            return saved is None or saved["state"] not in FINAL or (retry and saved["state"] != "succeeded")

        if any(needs_ollama(i) for i in self.plan if i["library"] == "08_agentic_automl"):
            self.check_ollama()
        self.r.add("PASS", "the lab is ready", "%.1f GB free on the drive with runs/" % free)

    def check_ollama(self):
        try:
            status, answer = self.http("/api/tags", base=OLLAMA)
            found = status == 200 and any(m["name"] == LLM for m in answer["models"])
        except (OSError, KeyError, TypeError) as e:
            raise RuntimeError("Can't use Ollama (%s). Start Ollama, then run the same command again." % e)
        if not found:
            raise RuntimeError("Ollama doesn't have %s." % LLM)

    def get_split(self, dataset, seed):
        if (dataset, seed) in self.made:
            return self.made[dataset, seed]
        task, ref = DATASETS[dataset]
        if ref is None:
            uploaded = self.need("/api/datasets/upload?name=compare_nonlinear.csv", raw=nonlinear_csv())
            body = {"dataset": uploaded["ref"], "target": "target", "drop": []}
        else:
            data = self.need("/api/datasets/preview?ref=%s&rows=%d&seed=%d" % (
                urllib.parse.quote(ref), ROWS, seed))
            body = {"dataset": ref, "target": data["target"], "rows": ROWS,
                    "drop": [c["name"] for c in data["columns"] if c["likely_id"]]}
        made = self.make_split(dict(body, task=task, seed=seed, test_size=TEST_SIZE))
        split = made["split"]
        self.made[dataset, seed] = split
        self.r.line("Split %s: %s, features %d, notes %s" % (
            split["id"], split["rows"], len(split["features"]), split["notes"] or "none"))
        if split["classes"]:
            for part in ("train", "test"):
                with open(str(RUNS / "_splits" / split["id"] / (part + ".csv")), encoding="utf-8",
                          newline="") as f:
                    values = [row[split["target"]] for row in csv.DictReader(f)]
                self.r.line("       %s classes: %s" % (part, {c: values.count(c) for c in split["classes"]}))
        item = {"dataset": dataset, "seed": seed, "library": "baseline"}
        details = self.wait(made["baseline_run"]["id"])
        self.finish_run(made["baseline_run"]["id"], "%s seed %d baseline" % (dataset, seed))
        if details["status"]["state"] in FINAL:
            self.record(item, details)
        return split

    def record(self, item, details):
        status, result, trace = details["status"], details["result"], details["trace"]
        entry = {"dataset": item["dataset"], "seed": item["seed"], "library": item["library"],
                 "run": status["id"], "state": status["state"], "error": status["error"]}
        if result:
            entry.update(scores=result["test_scores"], fit=result["timing"]["fit_seconds"],
                         predict=result["timing"]["test_predict_seconds"], mb=result["model_bytes"] / 1024 ** 2,
                         trials=len(trace["trials"]), model=trace["final_model"]["name"])
        self.records.append(entry)

    def saved_run(self, item, split, retry):
        """Return the saved run's ID if it can be used, or None if this run must start again."""
        run_id = self.state["runs"].get(item["key"])
        if run_id is None:
            return None
        status, details = self.http("/api/runs/" + run_id)
        if status == 400:
            self.r.add("WARN", item["key"] + ": the saved run can't be read, so it will start again", run_id)
            return None
        if status != 200:
            raise RuntimeError("Can't read the saved run %s (%d)." % (run_id, status))
        config, state = details["config"], details["status"]["state"]
        if (config["library"], config["split_id"], config["controls"]) != (
                item["library"], split["id"], item["settings"]):
            raise RuntimeError("Saved run %s doesn't match the plan for %s." % (run_id, item["key"]))
        if state in ACTIVE:
            self.started_runs.append(run_id)  # if we stop, this run will also be cancelled
            return run_id
        if state not in FINAL or (retry and state != "succeeded"):
            self.r.line("%s: starting again (the saved run is %s)" % (item["key"], state))
            return None
        return run_id

    def run_item(self, item, number, retry):
        split = self.get_split(item["dataset"], item["seed"])
        label = "%s seed %d %s" % (item["dataset"], item["seed"], item["library"])
        run_id = self.saved_run(item, split, retry)
        self.r.line("Run %d of %d: %s (%s)" % (number, len(self.plan), label,
                                                "saved run " + run_id if run_id else "new run"))
        if run_id is None:
            if item["library"] == "08_agentic_automl":
                self.check_ollama()
            run_id = self.start(item["library"], split["id"], item["settings"])
            self.state["runs"][item["key"]] = run_id
            write_json(self.state_path, self.state)
        details = self.wait(run_id, HARD_LIMIT_S + 120)
        state = details["status"]["state"]
        if state not in FINAL:
            raise RuntimeError("Run %s is %s. Run the same command again to continue." % (run_id, state))
        if "Can't reach Ollama" in (details["status"]["error"] or ""):
            # This isn't a fair result for Agentic, so it must be run again.
            del self.state["runs"][item["key"]]
            write_json(self.state_path, self.state)
            raise RuntimeError("Ollama stopped during run %s. Start Ollama, then run the same command again."
                               % run_id)
        self.finish_run(run_id, label)
        self.record(item, details)
        if state == "succeeded":
            self.describe(item, details, label)

    def describe(self, item, details, label):
        trace, timing = details["trace"], details["result"]["timing"]
        self.r.line("       final model %s, %d trials, validation: %s, chosen trial: %s" % (
            trace["final_model"]["name"], len(trace["trials"]), trace.get("validation"),
            trace.get("chosen_trial")))
        self.r.line("       most important: %s" % [
            (f["feature"], round(f["importance"], 4)) for f in details["result"]["explanation"]["features"][:4]])
        if item["library"] == "05_tpot" and len(trace["trials"]) < MIN_TPOT_PIPELINES:
            self.r.add("WARN", label + ": the TPOT search was small", "%d pipelines, but at least %d are needed" % (
                len(trace["trials"]), MIN_TPOT_PIPELINES))
        if item["library"] == "07_tabpfn":
            self.r.line("       " + trace["final_model"]["description"])
        if item["library"] == "08_agentic_automl":
            self.r.line("       %d rounds, %.1f s waiting for the LLM" % (
                len(trace["rounds"]), sum(r["llm_seconds"] for r in trace["rounds"])))
        if timing["fit_seconds"] > 1.25 * BUDGET_S:
            self.r.add("WARN", label + ": training went well over the time limit",
                       "%.1f s instead of %d s" % (timing["fit_seconds"], BUDGET_S))

    def run_all(self, retry):
        group = None
        for number, item in enumerate(self.plan, 1):
            if group != (item["dataset"], item["seed"]):
                group = (item["dataset"], item["seed"])
                self.r.section("%s, seed %d" % group)
            self.run_item(item, number, retry)
        if self.fingerprint() != self.state["id"]:
            raise RuntimeError("The code or Docker image changed during the comparison, so the results may be "
                               "mixed. Don't use them.")


def show_plan(plan):
    print("%d library runs and %d baselines. All the settings are valid." % (
        len(plan), len(DATASETS) * len(SEEDS)))
    print("%d rows per dataset (%d%% for testing), seeds %s" % (ROWS, round(TEST_SIZE * 100), list(SEEDS)))
    for dataset, (task, ref) in DATASETS.items():
        print("\n%s: %s, %s" % (dataset, task, ref or "CSV created by this script"))
        for item in sorted((i for i in plan if i["dataset"] == dataset and i["seed"] == SEEDS[0]),
                           key=lambda i: i["library"]):
            print("  %s: %s" % (item["library"], json.dumps(item["settings"])))
    print()
    for note in NOTES:
        print("- " + note)


def main():
    parser = argparse.ArgumentParser(description="Compare all 8 libraries. Run it again to continue.")
    parser.add_argument("--plan", action="store_true", help="show and check the plan without starting anything")
    parser.add_argument("--retry-failed", action="store_true", help="try failed or timed-out runs again")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    plan = make_plan()  # checks every setting before anything starts
    if args.plan:
        show_plan(plan)
        return 0

    report = CompareReport()
    tests = Comparison(report, plan)
    began, before, finished = time.monotonic(), None, False
    report.line("Log file: %s" % report.path)
    try:
        report.section("Checks before starting")
        tests.check_ready(args.retry_failed)
        report.line("Settings (the seed changes for each round, where a library has that setting):")
        for item in plan[:len(SETTINGS) * len(DATASETS)]:
            report.line("  %s: %s" % (item["key"], json.dumps(item["settings"])))
        before = tests.snapshot()
        tests.run_all(args.retry_failed)
        finished = True
    except KeyboardInterrupt:
        report.add("WARN", "stopped with Ctrl+C", "Run the same command again to continue.")
    except Exception as e:
        report.add("FAIL", "the script stopped early", e)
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
        passed = report.summary(finished, time.monotonic() - began, tests.records, len(plan))
        print("\nLog file: %s" % report.path)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
