"""H2O adapter. H2O runs in a local Java process, which the lab stops when the job ends.

Evidence comes from H2O's leaderboard, event log and stacking model.
"""
import json
import math

import h2o
from h2o.automl import H2OAutoML, get_leaderboard

from lab.contracts import LabError, read_json, write_json

TARGET = "lab_target"
METRIC = {"binary": "AUC", "multiclass": "logloss", "regression": "RMSE"}


class Adapter:
    def __init__(self, meta, controls, run_dir, log):
        self.meta, self.controls, self.run_dir, self.log = meta, controls, run_dir, log
        self.automl = self.model = None
        # Short column names avoid clashes and special characters.
        self.names = {c["name"]: "x%d" % i for i, c in enumerate(meta["features"])}
        self.types = {self.names[c["name"]]: "numeric" if c["kind"] == "numeric" else "enum"
                      for c in meta["features"]}

    def _start(self):
        h2o.init(ip="127.0.0.1", bind_to_localhost=True, nthreads=self.controls["threads"],
                 max_mem_size="2G", ice_root="/tmp")
        h2o.no_progress()

    def _frame(self, X, y=None):
        data, types = X.rename(columns=self.names), dict(self.types)
        if y is not None:
            if self.meta["task"] == "regression":
                data[TARGET], types[TARGET] = y, "numeric"
            else:
                data[TARGET], types[TARGET] = ["class_%d" % v for v in y], "enum"
        return h2o.H2OFrame(data, column_types=types)

    def fit(self, X, y):
        c = self.controls
        settings = {"max_runtime_secs": c["time_limit_s"], "include_algos": c["algorithms"],
                    "nfolds": c["n_splits"], "seed": c["seed"], "sort_metric": METRIC[self.meta["task"]],
                    "verbosity": "info"}
        if c["max_models"]:
            settings["max_models"] = c["max_models"]
        write_json(self.run_dir / "h2o_settings.json", settings)
        self._start()
        self.log.add("measured", "train", "These exact settings were passed to H2O", settings,
                     evidence="h2o_settings.json")
        self.automl = H2OAutoML(**settings)
        self.automl.train(x=list(self.names.values()), y=TARGET, training_frame=self._frame(X, y))
        self.model = self.automl.leader
        if self.model is None:
            raise LabError("H2O didn't finish any models. Try a longer time limit.")

    def collect_trace(self):
        board = get_leaderboard(self.automl, extra_columns="ALL").as_data_frame()
        board.to_csv(str(self.run_dir / "leaderboard.csv"), index=False)
        self.automl.event_log.as_data_frame().to_csv(str(self.run_dir / "h2o_events.csv"), index=False)
        rows = json.loads(board.to_json(orient="records"))
        for row in rows:
            self.log.add("library", "search", "Trained %s" % row["model_id"], row, evidence="leaderboard.csv")
        best = self.model.model_id
        self.log.add("library", "choose", "H2O's leader is %s" % best, {"ranked_by": METRIC[self.meta["task"]]},
                     evidence="leaderboard.csv")
        write_json(self.run_dir / "column_names.json", self.names)

        weights, missing = [], ["H2O's event log shows what ran, but doesn't explain each choice."]
        if "StackedEnsemble" in best:
            try:
                coefficients = self.model.metalearner().coef_norm()
                weights = [{"model": k, "normalized_coefficient": float(v)} for k, v in coefficients.items()
                           if isinstance(v, (int, float)) and math.isfinite(v)]
            except Exception as e:
                missing.append("The stacking weights couldn't be read (%s)." % type(e).__name__)
            if not weights:
                missing.append("This stacking model doesn't provide simple weights.")
        return {
            "metric": METRIC[self.meta["task"]],
            "loss_meaning": "H2O ranks its models by %s." % METRIC[self.meta["task"]],
            "validation": "%d-fold cross-validation" % self.controls["n_splits"],
            "trials": rows,
            "chosen_trial": best,
            "stacking_weights": weights,
            "final_model": {"name": best, "description": "H2O algorithm: %s" % self.model.algo},
            "not_available": missing,
        }

    def predict(self, X):
        out = self.model.predict(self._frame(X)).as_data_frame()
        if self.meta["task"] == "regression":
            return out["predict"].to_numpy()
        return out[["class_%d" % i for i in range(len(self.meta["classes"]))]].to_numpy()

    def save(self, model_dir):
        path = h2o.save_model(self.model, path=str(model_dir), force=True)
        write_json(model_dir / "model_file.json", {"file": path.replace("\\", "/").rsplit("/", 1)[-1]})

    def load(self, model_dir):
        self._start()
        self.model = h2o.load_model(str(model_dir / read_json(model_dir / "model_file.json")["file"]))
