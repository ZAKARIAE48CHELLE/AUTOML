"""TPOT adapter. Evidence comes from TPOT's table of evaluated pipelines."""
import json
import os

os.environ.setdefault("DASK_TEMPORARY_DIRECTORY", "/tmp")  # keep Dask's temporary files out of the run folder

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402
from tpot import TPOTEstimator  # noqa: E402

from lab.contracts import LabError, write_json  # noqa: E402

# roc_auc_ovr uses probabilities, so every chosen classifier can return them.
SCORER = {"binary": "roc_auc_ovr", "multiclass": "neg_log_loss", "regression": "neg_root_mean_squared_error"}


class Adapter:
    def __init__(self, meta, controls, run_dir, log):
        self.meta, self.controls, self.run_dir, self.log = meta, controls, run_dir, log
        self.prepare = self.tpot = self.model = None

    def _prepared(self, X):
        """Prepared data with simple column names (x0, x1...), listed in prepared_columns.json."""
        values = self.prepare.transform(X)
        return pd.DataFrame(values, columns=["x%d" % i for i in range(values.shape[1])])

    def fit(self, X, y):
        c, task = self.controls, self.meta["task"]
        numeric = [f["name"] for f in self.meta["features"] if f["kind"] == "numeric"]
        text = [f["name"] for f in self.meta["features"] if f["kind"] != "numeric"]
        self.prepare = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median"), numeric),
            ("text", make_pipeline(SimpleImputer(strategy="constant", fill_value="(missing)", missing_values=None),
                                   OneHotEncoder(handle_unknown="ignore", sparse_output=False)), text),
        ], sparse_threshold=0)
        self.prepare.fit(X)
        write_json(self.run_dir / "prepared_columns.json",
                   {"x%d" % i: str(n) for i, n in enumerate(self.prepare.get_feature_names_out())})

        settings = {
            "search_space": c["search_space"],
            "scorers": [SCORER[task]],
            "scorers_weights": [1],
            "classification": task != "regression",
            "cv": c["n_splits"],
            "population_size": c["population_size"],
            "generations": c["generations"],
            "max_time_mins": c["time_limit_s"] / 60,
            "max_eval_time_mins": c["pipeline_limit_s"] / 60,
            "n_jobs": c["threads"],
            "memory_limit": "1500MB",
            "random_state": c["seed"],
            "verbose": 2,
        }
        write_json(self.run_dir / "tpot_settings.json", settings)
        self.log.add("measured", "train", "These exact settings were passed to TPOT", settings,
                     evidence="tpot_settings.json")
        self.tpot = TPOTEstimator(**settings)
        self.tpot.fit(self._prepared(X), y)
        self.model = getattr(self.tpot, "fitted_pipeline_", None)
        if self.model is None:
            raise LabError("TPOT didn't find a working pipeline. Try a longer time limit, and see output.log.")

    def collect_trace(self):
        scorer = SCORER[self.meta["task"]]
        table = self.tpot.evaluated_individuals.copy()
        # TPOT names this column after the scoring function (not the scorer we asked for).
        score_column = self.tpot.objective_names[0]
        if score_column not in table:
            raise LabError("TPOT's table has no score column named '%s'." % score_column)
        out = pd.DataFrame({"id": [str(i) for i in table.index]})
        for column, name in (("Generation", "generation"), (score_column, "cv_score"), ("Eval Error", "status"),
                             ("Variation_Function", "created_by"), ("Parents", "parents"),
                             ("Instance", "pipeline")):
            if column in table:
                values = table[column]
                if name in ("created_by", "parents", "pipeline", "status"):
                    values = values.map(lambda v: None if v is None or (isinstance(v, float) and v != v)
                                        else " ".join(str(v).split())[:500])
                else:
                    values = pd.to_numeric(values, errors="coerce")
                out[name] = values.to_numpy()
        out.to_csv(str(self.run_dir / "evaluated_pipelines.csv"), index=False)
        rows = json.loads(out.to_json(orient="records"))

        generations = []
        if {"generation", "cv_score"} <= set(out.columns):
            for number, group in out.groupby("generation"):
                scores = group["cv_score"].dropna()
                generations.append({"generation": int(number), "pipelines": len(group), "scored": len(scores),
                                    "best_cv_score": float(scores.max()) if len(scores) else None})
            for g in generations:
                self.log.add("derived", "search", "Generation %d: %d of %d pipelines got a score"
                             % (g["generation"], g["scored"], g["pipelines"]), g,
                             evidence="evaluated_pipelines.csv",
                             rule="Rows in TPOT's table are grouped by generation, then counted. "
                                  "The best score is the highest cv_score in the group.")

        description = str(self.model)
        (self.run_dir / "final_pipeline.txt").write_text(description, encoding="utf-8")
        steps = getattr(self.model, "steps", None)
        name = type(steps[-1][1]).__name__ if steps else type(self.model).__name__
        self.log.add("library", "choose", "TPOT's final pipeline ends with %s" % name, evidence="final_pipeline.txt")
        return {
            "metric": scorer,
            "score_column": score_column,
            "loss_meaning": "Higher cv_score is better (the sign of error metrics is changed).",
            "validation": "%d-fold cross-validation" % self.controls["n_splits"],
            "generations": generations,
            "trials": rows,
            "final_model": {"name": name, "description": description},
            "not_available": [
                "TPOT records how pipelines were created, but not why a change helped.",
                "The lab doesn't match the final pipeline to a row in the table, because TPOT doesn't give its ID.",
                "Missing values and text columns are prepared once, using all the training rows, before TPOT's "
                "cross-validation. This can make its validation scores slightly too optimistic. "
                "The test rows aren't used.",
            ],
        }

    def predict(self, X):
        data = self._prepared(X)
        return self.model.predict(data) if self.meta["task"] == "regression" else self.model.predict_proba(data)

    def save(self, model_dir):
        joblib.dump({"prepare": self.prepare, "model": self.model}, str(model_dir / "model.joblib"))

    def load(self, model_dir):
        saved = joblib.load(str(model_dir / "model.joblib"))
        self.prepare, self.model = saved["prepare"], saved["model"]
