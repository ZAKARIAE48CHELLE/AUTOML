"""Find out why TPOT and H2O had weak results in the full test. Uses real runs and saves one log.

    python tests/investigate.py                 both
    python tests/investigate.py --only tpot     only TPOT (or h2o)

TPOT: use the same two CSV splits with bigger and bigger searches.
H2O:  use its own dataset with other seeds, more rows and simpler models.

The lab must already be running, with no active jobs. Don't use it during the runs.
Ctrl+C stops the script and cancels only the jobs it started. Nothing is deleted.

Log: runs/_test_logs/investigate_<date>.log
The test scores are only used to find the problem. Don't use them to choose settings or rank libraries.
"""
import argparse
import csv
import math
import shutil
import sys
import time
import traceback

sys.dont_write_bytecode = True

from full_test import ACTIVE, METRIC, RUNS, Report, Tests  # noqa: E402

HARD_LIMIT_S = 1500

# name, generations, pipelines per generation, search seconds
TPOT_SEARCHES = [("tiny (same as the full test)", 1, 4, 90), ("medium", 3, 10, 240), ("large", 5, 20, 720)]

# name, rows, split seed (this seed also changes the generated data), settings to change
H2O_MIXED = {"algorithms": ["GLM", "DRF", "StackedEnsemble"]}  # same models as the full test
H2O_CASES = [
    ("same as the full test", 300, 42, H2O_MIXED),
    ("only GLM (a linear model)", 300, 42, {"algorithms": ["GLM"]}),
    ("only DRF (random forest)", 300, 42, {"algorithms": ["DRF"]}),
    ("another seed (7)", 300, 7, H2O_MIXED),
    ("another seed (123)", 300, 123, H2O_MIXED),
    ("2,000 rows", 2000, 42, H2O_MIXED),
    ("5,000 rows", 5000, 42, H2O_MIXED),
    ("5,000 rows, only GLM", 5000, 42, {"algorithms": ["GLM"]}),
]


class InvestigationReport(Report):
    def __init__(self):
        folder = RUNS / "_test_logs"
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / time.strftime("investigate_%Y%m%d_%H%M%S.log")
        self.file = open(str(self.path), "w", encoding="utf-8")
        self.section_name = "start"
        self.results = []
        self.rows = []  # the lines shown again in the summary

    def row(self, text):
        self.rows.append(text)
        self.line("RESULT " + text)

    def summary(self, finished, seconds):
        self.section("SUMMARY")
        self.line("Script %s after %.1f minutes" % ("FINISHED" if finished else "DID NOT FINISH", seconds / 60))
        for text in self.rows:
            self.line("  " + text)
        for status in ("FAIL", "WARN"):
            found = [r for r in self.results if r[1] == status]
            self.line("%s: %d" % (status, len(found)))
            for section, _, name, detail in found:
                self.line("  - [%s] %s | %s" % (section, name, detail[:300]))
        self.line("How to read the results:")
        self.line("  - TPOT: if bigger searches score much better, the tiny search is a likely cause. If they "
                  "don't, look at the pipelines that failed and at how the data was prepared.")
        self.line("  - H2O: if the AUC stays below 0.5 with more rows, the class order could be wrong. If it "
                  "changes a lot with few positive rows, but is good with more rows, chance is a likely cause.")
        self.line("  - AUC error is only an estimate. It's unreliable when there are few positive rows.")
        self.line("  - Each case ran once, so a difference doesn't prove the cause.")
        failed = any(r[1] == "FAIL" for r in self.results)
        self.line("RUNS: " + ("INCOMPLETE" if not finished else "SOME CHECKS FAILED" if failed else "ALL SUCCEEDED"))
        self.file.close()
        return finished and not failed


def auc_error(auc, positives, negatives):
    """Estimate the standard error of an AUC (Hanley and McNeil, 1982)."""
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    variance = (auc * (1 - auc) + (positives - 1) * (q1 - auc * auc)
                + (negatives - 1) * (q2 - auc * auc)) / (positives * negatives)
    return math.sqrt(max(variance, 0.0))


def scores_text(scores):
    return ", ".join("%s %.4f" % item for item in scores.items())


class Investigation(Tests):
    def run_case(self, library, split_id, settings, label):
        run_id = self.start(library, split_id, dict(settings, hard_timeout_s=HARD_LIMIT_S))
        self.wait(run_id, HARD_LIMIT_S + 120)
        return self.finish_run(run_id, label)

    def baseline_scores(self, made, label):
        details = self.finish_run(made["baseline_run"]["id"], label + " baseline")
        if not details:
            return None
        self.r.row("%s | baseline | %s" % (label, scores_text(details["result"]["test_scores"])))
        return details["result"]["test_scores"]

    # ---------------------------------------------------------------- TPOT
    def tpot_task(self, task):
        # Same data and choices as the full test, so this is the same split.
        uploaded = self.need("/api/datasets/upload?name=full_test_%s.csv" % task, raw=self.make_csv(task))
        made = self.make_split({"dataset": uploaded["ref"], "target": "target", "task": task,
                                "drop": ["customer_id"]})
        self.r.line("Split %s, rows %s" % (made["split"]["id"], made["split"]["rows"]))
        self.baseline_scores(made, "TPOT CSV " + task)
        for name, generations, population, seconds in TPOT_SEARCHES:
            label = "TPOT CSV %s, %s" % (task, name)
            self.safely(label, self.tpot_search, made["split"]["id"], label,
                        {"generations": generations, "population_size": population, "time_limit_s": seconds,
                         "n_splits": 2})  # the same for every search, so only the search size changes

    def tpot_search(self, split_id, label, settings):
        details = self.run_case("05_tpot", split_id, settings, label)
        if not details:
            return
        trace, result = details["trace"], details["result"]
        trials = trace["trials"]
        scored = [t for t in trials if t.get("cv_score") is not None]
        best = max(scored, key=lambda t: t["cv_score"]) if scored else None
        self.r.row("%s | %s | %d pipelines, %d scored, best CV %s (%s) | training %.0f s | final %s" % (
            label, scores_text(result["test_scores"]), len(trials), len(scored),
            "%.4f" % best["cv_score"] if best else "none", trace["metric"],
            result["timing"]["fit_seconds"], trace["final_model"]["name"]))
        statuses = {}
        for trial in trials:
            if trial.get("cv_score") is None:
                status = str(trial.get("status"))[:150]
                statuses[status] = statuses.get(status, 0) + 1
        self.r.line("       without a score, by status: %s" % (statuses or "none"))
        for generation in trace["generations"]:
            self.r.line("       %s" % generation)
        for trial in sorted(scored, key=lambda t: -t["cv_score"])[:5]:
            self.r.line("       CV %.4f | %s" % (trial["cv_score"], str(trial.get("pipeline"))[:300]))
        self.r.block("final pipeline", trace["final_model"]["description"], 25)
        self.r.line("       most important: %s" % [
            (f["feature"], round(f["importance"], 4)) for f in result["explanation"]["features"][:4]])

    # ----------------------------------------------------------------- H2O
    def h2o_case(self, name, rows, seed, changes):
        label = "H2O " + name
        data = self.need("/api/datasets/preview?ref=synthetic:03_h2o_automl&rows=%d&seed=%d" % (rows, seed))
        made = self.make_split({"dataset": data["ref"], "target": data["target"], "task": "binary", "rows": rows,
                                "seed": seed, "drop": [c["name"] for c in data["columns"] if c["likely_id"]]})
        split = made["split"]
        counts = {}
        for part in ("train", "test"):
            with open(str(RUNS / "_splits" / split["id"] / (part + ".csv")), encoding="utf-8", newline="") as f:
                values = [row[split["target"]] for row in csv.DictReader(f)]
            counts[part] = {c: values.count(c) for c in split["classes"]}
        self.r.line("Split %s, positive class '%s', class counts %s" % (split["id"], split["classes"][1], counts))
        negatives, positives = (counts["test"][c] for c in split["classes"])
        baseline = self.baseline_scores(made, label)
        if baseline:
            self.r.line("       baseline AUC error: about %.3f" % auc_error(
                baseline["roc_auc"], positives, negatives))

        settings = dict({"time_limit_s": 90, "max_models": 3, "n_splits": 4}, **changes)
        details = self.run_case("03_h2o_automl", split["id"], settings, label)
        if not details:
            return
        trace, scores = details["trace"], details["result"]["test_scores"]
        leader = next((t for t in trace["trials"] if t["model_id"] == trace["chosen_trial"]), {})
        self.r.row("%s | test AUC %.4f (error about %.3f), F1 %.4f | leader's CV AUC %s | "
                   "%d positive test rows of %d, %d positive training rows | %s" % (
                       label, scores["roc_auc"], auc_error(scores["roc_auc"], positives, negatives),
                       scores["f1"], leader.get("auc"), positives, positives + negatives,
                       counts["train"][split["classes"][1]], trace["chosen_trial"]))
        for trial in trace["trials"]:
            self.r.line("       CV AUC %s, logloss %s | %s" % (
                trial.get("auc"), trial.get("logloss"), trial["model_id"]))
        self.r.line("       most important: %s" % [
            (f["feature"], round(f["importance"], 4)) for f in details["result"]["explanation"]["features"][:5]])

    def investigate(self, chosen):
        if "tpot" in chosen:
            for task in ("binary", "multiclass"):
                self.r.section("TPOT " + task)
                self.r.line("Main score: %s" % METRIC[task])
                self.safely("TPOT " + task, self.tpot_task, task)
        if "h2o" in chosen:
            self.r.section("H2O")
            for case in H2O_CASES:
                self.safely("H2O " + case[0], self.h2o_case, *case)


def main():
    parser = argparse.ArgumentParser(description="Find out why TPOT and H2O had weak results.")
    parser.add_argument("--only", choices=["tpot", "h2o"], help="only investigate this library")
    args = parser.parse_args()
    chosen = [args.only] if args.only else ["tpot", "h2o"]
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")

    report = InvestigationReport()
    tests = Investigation(report, [])
    began, finished = time.monotonic(), False
    report.line("Log file: %s" % report.path)
    try:
        report.section("Checks before starting")
        try:
            active = [r["id"] for r in tests.need("/api/runs")["runs"] if r["state"] in ACTIVE]
            labels = {p["id"]: p["lab"]["testing"] for p in tests.need("/api/projects")["projects"]}
        except (OSError, RuntimeError) as e:
            raise RuntimeError("Can't use the lab (%s). If it's stopped, run 'docker compose start' in "
                               "automl_projects, then try again." % e)
        if active:
            raise RuntimeError("The lab is busy with %s. Wait for it to finish, then try again." % active)
        free = shutil.disk_usage(str(RUNS)).free / 1024 ** 3
        if free < 5:
            raise RuntimeError("Only %.1f GB is free on the drive with runs/. At least 5 GB is needed." % free)
        report.add("PASS", "the lab is ready", "%.1f GB free on the drive with runs/" % free)
        same = len(labels) == 8 and set(labels.values()) == {"tested"}
        report.add("PASS" if same else "WARN", "all 8 libraries show 'tested'",
                   "" if same else "%s. Did you restart the lab?" % labels)
        tests.investigate(chosen)
        finished = True
    except KeyboardInterrupt:
        report.add("WARN", "stopped with Ctrl+C")
    except Exception as e:
        report.add("FAIL", "the script stopped early", e)
        report.block("traceback", traceback.format_exc())
    finally:
        try:
            tests.cancel_own_runs()
        except KeyboardInterrupt:
            finished = False
        passed = report.summary(finished, time.monotonic() - began)
        print("\nLog file: %s" % report.path)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
