"""PyCaret adapter (Python 3.11). Evidence comes from PyCaret's comparison and tuning tables."""
import json

import joblib
from pycaret.classification import ClassificationExperiment
from pycaret.regression import RegressionExperiment

from lab.contracts import LabError, write_json

TARGET = "__lab_target__"
METRIC = {"binary": "AUC", "multiclass": "Accuracy", "regression": "RMSE"}
# The lab's names -> PyCaret's names
NAMES = {
    "classification": {"linear": "lr", "knn": "knn", "tree": "dt", "random_forest": "rf",
                       "extra_trees": "et", "boosting": "gbc", "lightgbm": "lightgbm"},
    "regression": {"linear": "lr", "ridge": "ridge", "knn": "knn", "tree": "dt", "random_forest": "rf",
                   "extra_trees": "et", "boosting": "gbr", "lightgbm": "lightgbm"},
}


class Adapter:
    def __init__(self, meta, controls, run_dir, log):
        self.meta, self.controls, self.run_dir, self.log = meta, controls, run_dir, log
        self.model = None
        self.compared, self.tuned, self.steps = [], [], {}

    def _table(self, frame, name, index_name):
        frame = frame.rename_axis(index=index_name).reset_index()  # PyCaret may already name the index
        frame.to_csv(str(self.run_dir / name), index=False)
        return json.loads(frame.to_json(orient="records"))

    def fit(self, X, y):
        c, task = self.controls, self.meta["task"]
        regression = task == "regression"
        names = NAMES["regression" if regression else "classification"]
        metric = METRIC[task]
        setup = {"target": TARGET, "train_size": 0.8, "fold": c["n_splits"], "session_id": c["seed"],
                 "n_jobs": c["threads"], "normalize": c["normalize"], "use_gpu": False, "html": False,
                 "verbose": False, "log_experiment": False, "memory": False}
        compare = {"include": [names[m] for m in c["models"]], "sort": metric, "n_select": 1, "verbose": False,
                   "budget_time": c["time_limit_s"] / 60, "errors": "ignore"}
        write_json(self.run_dir / "pycaret_settings.json",
                   {"setup": setup, "compare_models": compare, "tuning_trials": c["tuning_trials"]})
        self.log.add("measured", "train", "These exact settings were passed to PyCaret",
                     {"setup": setup, "compare_models": compare}, evidence="pycaret_settings.json")

        exp = RegressionExperiment() if regression else ClassificationExperiment()
        exp.setup(data=X.assign(**{TARGET: y}), **setup)
        best = exp.compare_models(**compare)
        if best is None or (isinstance(best, list) and not best):
            raise LabError("PyCaret didn't finish any models. Try a longer time limit, and see output.log.")
        self.compared = self._table(exp.pull(), "comparison.csv", "model_id")
        self.steps["compared_best"] = type(best).__name__
        for row in self.compared:
            self.log.add("library", "search", "Compared %s" % row.get("Model", row["model_id"]), row,
                         evidence="comparison.csv")

        if c["tuning_trials"]:
            best = exp.tune_model(best, n_iter=c["tuning_trials"], optimize=metric, choose_better=True,
                                  verbose=False)
            self.tuned = self._table(exp.pull(), "tuning.csv", "fold")
            self.log.add("library", "tune", "Ran %d tuning trials on %s"
                         % (c["tuning_trials"], self.steps["compared_best"]),
                         {"scores_by_fold": self.tuned}, evidence="tuning.csv")
        self.model = exp.finalize_model(best)  # retrains on all the training rows

    def collect_trace(self):
        final = self.model.steps[-1][1]
        name = type(getattr(final, "estimator", final)).__name__
        description = str(self.model)
        (self.run_dir / "pipeline.txt").write_text(description, encoding="utf-8")
        self.log.add("library", "choose", "Final pipeline uses %s" % name,
                     {"ranked_by": METRIC[self.meta["task"]]}, evidence="pipeline.txt")
        missing = ["PyCaret keeps 20% of the training rows aside for its own checks. Finalizing the model retrains "
                   "it on all the training rows, but never on the lab's test rows.",
                   "PyCaret's results don't explain its choices beyond the scores."]
        if self.tuned:
            missing.append("The tuning table shows scores for each fold, not every set of settings that was tried. "
                           "If tuning didn't help, PyCaret keeps the original model.")
        return {
            "metric": METRIC[self.meta["task"]],
            "loss_meaning": "Models are ranked by %s (%s is better)." % (
                METRIC[self.meta["task"]], "lower" if self.meta["task"] == "regression" else "higher"),
            "validation": "%d-fold cross-validation" % self.controls["n_splits"],
            "trials": self.compared,
            "tuning": self.tuned,
            "chosen_trial": self.steps["compared_best"],
            "final_model": {"name": name, "description": description},
            "not_available": missing,
        }

    def predict(self, X):
        return self.model.predict(X) if self.meta["task"] == "regression" else self.model.predict_proba(X)

    def save(self, model_dir):
        joblib.dump(self.model, str(model_dir / "model.joblib"))

    def load(self, model_dir):
        self.model = joblib.load(str(model_dir / "model.joblib"))
