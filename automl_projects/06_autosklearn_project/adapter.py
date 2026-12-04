"""Auto-sklearn adapter (Python 3.9). Evidence comes from its trial results and leaderboard."""
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from autosklearn import metrics
from autosklearn.classification import AutoSklearnClassifier
from autosklearn.regression import AutoSklearnRegressor

from lab.contracts import LabError, write_json

METRIC = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "root_mean_squared_error"}
MISSING = "(missing)"


def rows_of(frame):
    return json.loads(frame.to_json(orient="records", default_handler=str))


class Adapter:
    def __init__(self, meta, controls, run_dir, log):
        self.meta, self.controls, self.run_dir, self.log = meta, controls, run_dir, log
        self.model = None
        self.codes = {}

    def _encode(self, X):
        """Text becomes whole numbers. 0 means the value wasn't in the training data."""
        out = {}
        for f in self.meta["features"]:
            name = f["name"]
            if f["kind"] == "numeric":
                out[name] = X[name].astype(float)
            else:
                codes = self.codes[name]
                out[name] = X[name].fillna(MISSING).map(lambda v, codes=codes: codes.get(v, 0)).astype(float)
        return pd.DataFrame(out).to_numpy(dtype=float)

    def fit(self, X, y):
        c, task = self.controls, self.meta["task"]
        for f in self.meta["features"]:
            if f["kind"] != "numeric":
                values = sorted(X[f["name"]].fillna(MISSING).unique())
                self.codes[f["name"]] = {v: i for i, v in enumerate(values, 1)}
        settings = {
            "time_left_for_this_task": c["time_limit_s"],
            "per_run_time_limit": min(c["pipeline_limit_s"], c["time_limit_s"] // 2),
            "initial_configurations_via_metalearning": c["metalearning_starts"],
            "ensemble_kwargs": {"ensemble_size": c["ensemble_size"]},
            "memory_limit": 2048,
            "n_jobs": c["threads"],
            "seed": c["seed"],
        }
        if c["eval_method"] == "cv":
            settings.update(resampling_strategy="cv", resampling_strategy_arguments={"folds": c["n_splits"]})
        else:
            settings["resampling_strategy"] = "holdout"
        write_json(self.run_dir / "autosklearn_settings.json", dict(settings, metric=METRIC[task]))
        self.log.add("measured", "train", "These exact settings were passed to Auto-sklearn",
                     dict(settings, metric=METRIC[task]), evidence="autosklearn_settings.json")

        kind = AutoSklearnRegressor if task == "regression" else AutoSklearnClassifier
        # Auto-sklearn needs a temporary folder that doesn't exist yet.
        work = str(Path(tempfile.mkdtemp(prefix="autosklearn-")) / "work")
        self.model = kind(metric=getattr(metrics, METRIC[task]), tmp_folder=work, **settings)
        data = self._encode(X)
        types = ["Numerical" if f["kind"] == "numeric" else "Categorical" for f in self.meta["features"]]
        self.model.fit(data, y, feat_type=types)
        if not self.model.get_models_with_weights():
            raise LabError("Auto-sklearn didn't find a working pipeline. Try a longer time limit, and see output.log.")
        if c["eval_method"] == "cv":
            self.model.refit(data, y)  # cross-validation models need training on all the training rows
            self.log.add("measured", "train", "Retrained the chosen pipelines on all the training rows")

    def collect_trace(self):
        results = self.model.cv_results_
        trials = pd.DataFrame({
            "id": np.arange(1, len(results["params"]) + 1),
            "status": [str(s) for s in results["status"]],
            "validation_score": np.asarray(results["mean_test_score"], dtype=float),
            "seconds": np.asarray(results["mean_fit_time"], dtype=float),
            "model": [str(p.get("classifier:__choice__") or p.get("regressor:__choice__"))
                      for p in results["params"]],
            "settings": [json.dumps({k: str(v) for k, v in p.items() if v is not None})[:1500]
                         for p in results["params"]],
        })
        # Failed trials get a placeholder score, which isn't a real result.
        trials.loc[~trials["status"].str.startswith("Success"), "validation_score"] = np.nan
        trials.to_csv(str(self.run_dir / "trials.csv"), index=False)
        for status, count in trials["status"].value_counts().items():
            self.log.add("derived", "search", "%d trial(s) ended as: %s" % (count, status),
                         {"status": status, "trials": int(count)}, evidence="trials.csv",
                         rule="Auto-sklearn's trials are counted by status.")

        board = self.model.leaderboard(detailed=True, ensemble_only=False, sort_by="cost").reset_index()
        board = board[[col for col in ("model_id", "rank", "ensemble_weight", "type", "cost", "duration", "status")
                       if col in board]]
        board.to_csv(str(self.run_dir / "leaderboard.csv"), index=False)
        (self.run_dir / "statistics.txt").write_text(self.model.sprint_statistics(), encoding="utf-8")
        members = self.model.get_models_with_weights()
        description = "\n\n".join("Weight %.4f:\n%s" % (weight, pipeline) for weight, pipeline in members)
        (self.run_dir / "ensemble.txt").write_text(description, encoding="utf-8")
        self.log.add("library", "search", "Auto-sklearn's run statistics",
                     {"statistics": self.model.sprint_statistics()}, evidence="statistics.txt")
        self.log.add("library", "choose", "The final ensemble has %d member(s)" % len(members),
                     {"weights": [float(w) for w, _ in members]}, evidence="ensemble.txt")
        return {
            "metric": METRIC[self.meta["task"]],
            "loss_meaning": "In the leaderboard, a lower cost is better. Cost and validation_score are different "
                            "measures. Failed trials don't have a score.",
            "validation": ("%d-fold cross-validation" % self.controls["n_splits"]
                           if self.controls["eval_method"] == "cv" else "one holdout set"),
            "trials": rows_of(trials),
            "leaderboard": rows_of(board),
            "final_model": {"name": "Ensemble of %d pipeline(s)" % len(members), "description": description},
            "not_available": [
                "Auto-sklearn doesn't explain why SMAC chose each set of settings.",
                "The trial list doesn't show which trials came from meta-learning.",
            ],
        }

    def predict(self, X):
        data = self._encode(X)
        return self.model.predict(data) if self.meta["task"] == "regression" else self.model.predict_proba(data)

    def save(self, model_dir):
        joblib.dump({"codes": self.codes, "model": self.model}, str(model_dir / "model.joblib"))

    def load(self, model_dir):
        saved = joblib.load(str(model_dir / "model.joblib"))
        self.codes, self.model = saved["codes"], saved["model"]
