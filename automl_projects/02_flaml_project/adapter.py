"""FLAML adapter: real training, with a trace read from FLAML's own log.

FLAML writes one JSON line per trial to flaml_search.log, because we set log_type="all".
The last line names the trial it chose. A background thread reads the file during the
search, so the dashboard can show progress live.
"""
import json
import math
import threading

import joblib
from flaml import AutoML

from lab.contracts import LabError, write_json
from lab.events import NO_REASON

LOG = "flaml_search.log"
MAIN_METRIC = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}
ONE_MINUS = {"roc_auc", "accuracy", "macro_f1", "r2"}


def number(value):
    """Return a normal number, or None if it isn't finite (JSON can't store infinity)."""
    value = float(value)
    return value if math.isfinite(value) else None


class Adapter:
    def __init__(self, meta, controls, run_dir, log):
        self.meta, self.controls, self.run_dir, self.log = meta, controls, run_dir, log
        self.model = None
        self.trials = []
        self.chosen_id = None
        self._offset = 0
        self._best = None
        self._seen = set()

    # ------------------------------------------------------------- training
    def settings(self):
        """The exact settings passed to FLAML."""
        c = self.controls
        metric = MAIN_METRIC[self.meta["task"]] if c["metric"] == "auto" else c["metric"]
        settings = {
            "task": "regression" if self.meta["task"] == "regression" else "classification",
            "metric": metric,
            "time_budget": c["time_limit_s"],
            "estimator_list": c["estimators"],
            "hpo_method": c["search_method"],
            "eval_method": c["eval_method"],
            "ensemble": c["ensemble"],
            "n_jobs": c["threads"],
            "seed": c["seed"],
            "log_type": "all",
            "log_file_name": str(self.run_dir / LOG),
            "verbose": 3,
        }
        if c["eval_method"] == "cv":
            settings["n_splits"] = c["n_splits"]
        if c["max_trials"]:
            settings["max_iter"] = c["max_trials"]
        return settings

    def fit(self, X, y):
        settings = self.settings()
        write_json(self.run_dir / "flaml_settings.json", settings)
        self.log.add("measured", "train", "These exact settings were passed to FLAML", settings,
                     evidence="flaml_settings.json")
        self.model = AutoML()
        stop = threading.Event()

        def follow():
            while not stop.wait(0.5):
                self._read_log()

        reader = threading.Thread(target=follow, daemon=True)
        reader.start()
        try:
            self.model.fit(X, y, **settings)
        finally:
            stop.set()
            reader.join()
            self._read_log()
        if self.model.model is None or not self.trials:
            raise LabError("FLAML didn't finish any trials. Try a longer search time.")

    def _read_log(self):
        path = self.run_dir / LOG
        if not path.exists():
            return
        with open(str(path), "rb") as f:
            f.seek(self._offset)
            chunk = f.read()
        complete = chunk[:chunk.rfind(b"\n") + 1]  # the last line may still be being written
        self._offset += len(complete)
        for line in complete.decode("utf-8").splitlines():
            record = json.loads(line)
            if "curr_best_record_id" in record:
                self.chosen_id = record["curr_best_record_id"]
            elif "record_id" in record:
                self._add_trial(record)

    def _add_trial(self, r):
        loss = number(r["validation_loss"])
        trial = {
            "id": r["record_id"],
            "model": r["learner"],
            "validation_loss": loss,
            "trial_seconds": r["trial_time"],
            "elapsed_seconds": r["wall_clock_time"],
            "training_rows": r["sample_size"],
            "settings": r["config"],
        }
        self.trials.append(trial)
        if trial["model"] not in self._seen:
            self._seen.add(trial["model"])
            self.log.add("library", "search", "Trial %d: first try of %s" % (trial["id"], trial["model"]),
                         trial, evidence=LOG)
        if loss is not None and (self._best is None or loss < self._best):
            previous, self._best = self._best, loss
            self.log.add("derived", "search", "Trial %d is the best so far (%s)" % (trial["id"], trial["model"]),
                         {"validation_loss": loss, "previous_best": previous}, evidence=LOG,
                         rule="Its validation loss is lower than in every earlier trial.")

    # ---------------------------------------------------------------- trace
    def collect_trace(self):
        requested = self.controls["estimators"]
        metric = self.settings()["metric"]
        chosen = next((t for t in self.trials if t["id"] == self.chosen_id), None)

        per_model = []
        for name in requested:
            tried = [t for t in self.trials if t["model"] == name]
            finite = [t["validation_loss"] for t in tried if t["validation_loss"] is not None]
            per_model.append({
                "model": name,
                "trials": len(tried),
                "seconds": sum(t["trial_seconds"] for t in tried),
                "best_validation_loss": min(finite) if finite else None,
                "status": ("not tried" if not tried else
                           "chosen" if chosen and chosen["model"] == name else "tried"),
            })
        not_tried = [p["model"] for p in per_model if p["status"] == "not tried"]
        if not_tried:
            self.log.add("derived", "search", "Not tried: %s" % ", ".join(not_tried),
                         {"models": not_tried, "reason": NO_REASON}, evidence=LOG,
                         rule="The model was allowed, but has no trials in FLAML's log.")

        if chosen:
            self.log.add("library", "choose", "FLAML chose trial %d (%s)" % (chosen["id"], chosen["model"]),
                         chosen, evidence=LOG)

        wrapper = self.model.model
        final = getattr(wrapper, "estimator", None)
        final = wrapper if final is None else final
        name = type(final).__name__
        stacked = name.startswith("Stacking")
        (self.run_dir / "final_model.txt").write_text(repr(final), encoding="utf-8")
        self.log.add("library", "choose", "Final model: %s" % name, {"stacked": stacked},
                     evidence="final_model.txt")
        if self.controls["ensemble"] and not stacked:
            self.log.add("derived", "choose", "Stacking was requested, but the final model is a single model",
                         {"reason": NO_REASON}, evidence="final_model.txt",
                         rule="The final model's class is %s, which isn't a stacking model." % name)

        return {
            "metric": metric,
            "loss_meaning": "loss = 1 - %s" % metric if metric in ONE_MINUS else "loss = %s" % metric,
            "validation": ("%d-fold cross-validation" % self.controls["n_splits"]
                           if self.controls["eval_method"] == "cv" else "one holdout set"),
            "trials": self.trials,
            "chosen_trial": self.chosen_id,
            "per_model": per_model,
            "final_model": {"name": name, "stacked": stacked, "description": repr(final)},
            "not_available": [
                "FLAML's log doesn't explain why it picked the next model or settings. "
                "It only shows what was tried and the result.",
                "The log doesn't include scores for each fold.",
            ],
        }

    # ---------------------------------------------------------------- model
    def predict(self, X):
        if self.meta["task"] == "regression":
            return self.model.predict(X)
        return self.model.predict_proba(X)

    def save(self, model_dir):
        joblib.dump(self.model, str(model_dir / "model.joblib"))

    def load(self, model_dir):
        self.model = joblib.load(str(model_dir / "model.joblib"))
