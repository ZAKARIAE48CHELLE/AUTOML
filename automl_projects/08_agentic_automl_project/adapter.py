"""Agentic adapter: the LLM proposes JSON plans, and fixed scikit-learn code trains them.

Each round: plan -> check against the allowed list -> cross-validate -> send the
validation scores back. The LLM never sees rows of data or test scores.
"""
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lab.contracts import LabError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_system import ALLOWED, OllamaPlanner, PlanError, first_messages, typed_params  # noqa: E402

CALLS = "llm_calls.jsonl"
SCORING = {"binary": "roc_auc", "multiclass": "neg_log_loss", "regression": "neg_root_mean_squared_error"}
MODELS = {
    "classification": {
        "logistic_regression": lambda p, seed, n: LogisticRegression(max_iter=1000, random_state=seed, **p),
        "random_forest": lambda p, seed, n: RandomForestClassifier(random_state=seed, n_jobs=n, **p),
        "extra_trees": lambda p, seed, n: ExtraTreesClassifier(random_state=seed, n_jobs=n, **p),
        "hist_gradient_boosting": lambda p, seed, n: HistGradientBoostingClassifier(random_state=seed, **p),
    },
    "regression": {
        "ridge": lambda p, seed, n: Ridge(random_state=seed, **p),
        "random_forest": lambda p, seed, n: RandomForestRegressor(random_state=seed, n_jobs=n, **p),
        "extra_trees": lambda p, seed, n: ExtraTreesRegressor(random_state=seed, n_jobs=n, **p),
        "hist_gradient_boosting": lambda p, seed, n: HistGradientBoostingRegressor(random_state=seed, **p),
    },
}


def profile(X, meta):
    """Summary statistics only: no rows and no category values."""
    columns = []
    for col in meta["features"]:
        s = X[col["name"]]
        info = {"name": col["name"], "kind": col["kind"], "missing_percent": round(100 * float(s.isna().mean()), 1),
                "different_values": int(s.nunique())}
        if col["kind"] == "numeric":
            info.update(min=round(float(s.min()), 4), max=round(float(s.max()), 4), mean=round(float(s.mean()), 4))
        columns.append(info)
    return {"task": meta["task"], "target": meta["target"], "rows": len(X),
            "number_of_classes": len(meta["classes"]) if meta["classes"] else None, "columns": columns}


class Adapter:
    def __init__(self, meta, controls, run_dir, log):
        self.meta, self.controls, self.run_dir, self.log = meta, controls, run_dir, log
        self.kind = "regression" if meta["task"] == "regression" else "classification"
        self.allowed = {m: ALLOWED[self.kind][m] for m in controls["models"]} if controls.get("models") else {}
        self.model = None
        self.trials = []
        self.rounds = []
        self.best = None

    def _pipeline(self, name, params):
        numeric = [c["name"] for c in self.meta["features"] if c["kind"] == "numeric"]
        text = [c["name"] for c in self.meta["features"] if c["kind"] != "numeric"]
        prepare = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("text", make_pipeline(SimpleImputer(strategy="constant", fill_value="(missing)", missing_values=None),
                                   OneHotEncoder(handle_unknown="ignore", sparse_output=False)), text),
        ], sparse_threshold=0)
        return make_pipeline(prepare, MODELS[self.kind][name](params, self.controls["seed"],
                                                             self.controls["threads"]))

    def fit(self, X, y):
        c = self.controls
        planner = OllamaPlanner(os.environ.get("LAB_OLLAMA_URL", "http://host.docker.internal:11434"),
                                c["llm"], c["seed"], c["threads"], self.run_dir / CALLS)
        folds = (KFold if self.kind == "regression" else StratifiedKFold)(
            n_splits=c["n_splits"], shuffle=True, random_state=c["seed"])
        messages = first_messages(profile(X, self.meta), self.allowed, c["candidates_per_round"])
        deadline = time.monotonic() + c["time_limit_s"]
        seen = set()

        for number in range(1, c["rounds"] + 1):
            if number > 1 and time.monotonic() > deadline:
                self.log.add("derived", "plan", "Stopped before round %d" % number,
                             rule="The time limit for starting new work has passed.")
                break
            try:
                plan, repairs, seconds = planner.plan(messages, self.allowed, c["candidates_per_round"], number)
            except PlanError as e:
                raise LabError(str(e))
            self.rounds.append({"round": number, "summary": plan.summary, "repairs": repairs,
                                "llm_seconds": seconds})
            self.log.add("library", "plan", "Round %d: the LLM proposed %d candidate(s)"
                         % (number, len(plan.candidates)),
                         {"summary": plan.summary, "repairs": repairs, "llm_seconds": round(seconds, 2)},
                         evidence=CALLS)

            results = []
            for candidate in plan.candidates:
                params = typed_params(candidate, self.allowed)
                key = (candidate.model, tuple(sorted(params.items())))
                if key in seen:
                    self.log.add("derived", "search", "Skipped a repeated candidate: %s" % candidate.model, params,
                                 rule="The same model and settings were already tried.")
                    continue
                if self.trials and time.monotonic() > deadline:
                    self.log.add("derived", "search", "Skipped: %s" % candidate.model, params,
                                 rule="The time limit for starting new work has passed.")
                    continue
                seen.add(key)
                results.append(self._try(candidate, params, X, y, folds, number))

            messages += [
                {"role": "assistant", "content": plan.model_dump_json()},
                {"role": "user", "content":
                    "Cross-validation results (higher is better, metric: %s): %s\n"
                    "Propose new candidates that could improve the score. Don't repeat any."
                    % (SCORING[self.meta["task"]], [
                        {k: r[k] for k in ("model", "settings", "cv_score", "error")} for r in results])},
            ]

        if self.best is None:
            raise LabError("None of the LLM's candidates could be trained. See the trials and output.log.")
        self.model = self._pipeline(self.best["model"], self.best["settings"])
        self.model.fit(X, y)

    def _try(self, candidate, params, X, y, folds, number):
        trial = {"id": len(self.trials) + 1, "round": number, "model": candidate.model, "settings": params,
                 "llm_reason": candidate.reason, "cv_score": None, "cv_std": None, "error": None}
        start = time.perf_counter()
        try:
            scores = cross_val_score(self._pipeline(candidate.model, params), X, y, cv=folds,
                                     scoring=SCORING[self.meta["task"]], error_score="raise")
            if not np.isfinite(scores).all():
                raise ValueError("Cross-validation returned an invalid score.")
            trial.update(cv_score=float(scores.mean()), cv_std=float(scores.std()))
        except Exception as e:  # keep the real error, and let the other candidates run
            trial["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
        trial["trial_seconds"] = time.perf_counter() - start
        self.trials.append(trial)
        self.log.add("measured", "search", "Trial %d: %s" % (trial["id"], candidate.model), trial,
                     evidence="trace.json")
        if trial["cv_score"] is not None and (self.best is None or trial["cv_score"] > self.best["cv_score"]):
            self.best = trial
        return trial

    def collect_trace(self):
        self.log.add("derived", "choose", "Chose trial %d (%s)" % (self.best["id"], self.best["model"]),
                     self.best, evidence="trace.json",
                     rule="It has the highest mean cross-validation score (the first one wins a tie). "
                          "Fixed code makes this choice, not the LLM.")
        description = repr(self.model)
        (self.run_dir / "pipeline.txt").write_text(description, encoding="utf-8")
        return {
            "metric": SCORING[self.meta["task"]],
            "loss_meaning": "Higher cv_score is better",
            "validation": "%d-fold cross-validation" % self.controls["n_splits"],
            "rounds": self.rounds,
            "trials": self.trials,
            "chosen_trial": self.best["id"],
            "final_model": {"name": type(self.model[-1]).__name__, "description": description},
            "not_available": [
                "The reasons are text written by the LLM. They may not be the real cause of its choices, "
                "and nothing checks that they are correct.",
            ],
        }

    def predict(self, X):
        return self.model.predict(X) if self.kind == "regression" else self.model.predict_proba(X)

    def save(self, model_dir):
        joblib.dump(self.model, str(model_dir / "model.joblib"))

    def load(self, model_dir):
        self.model = joblib.load(str(model_dir / "model.joblib"))
