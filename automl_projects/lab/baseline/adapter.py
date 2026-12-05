"""Baseline: one simple linear model with standard preparation and no search."""
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class Adapter:
    def __init__(self, meta, controls, run_dir, log):
        self.meta, self.controls, self.run_dir, self.log = meta, controls, run_dir, log
        self.model = None

    def fit(self, X, y):
        numeric = [c["name"] for c in self.meta["features"] if c["kind"] == "numeric"]
        text = [c["name"] for c in self.meta["features"] if c["kind"] != "numeric"]
        prepare = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("text", make_pipeline(SimpleImputer(strategy="constant", fill_value="(missing)", missing_values=None),
                                   OneHotEncoder(handle_unknown="ignore")), text),
        ])
        if self.meta["task"] == "regression":
            estimator = Ridge(random_state=self.controls["seed"])
        else:
            estimator = LogisticRegression(max_iter=1000, random_state=self.controls["seed"])
        self.model = make_pipeline(prepare, estimator)
        self.model.fit(X, y)

    def collect_trace(self):
        description = repr(self.model)
        (self.run_dir / "pipeline.txt").write_text(description, encoding="utf-8")
        name = type(self.model[-1]).__name__
        self.log.add("library", "model", "Trained one model: %s" % name, {"model": name}, evidence="pipeline.txt")
        return {"trials": [], "final_model": {"name": name, "description": description},
                "not_available": ["There are no trials, because the baseline doesn't search."]}

    def predict(self, X):
        if self.meta["task"] == "regression":
            return self.model.predict(X)
        return self.model.predict_proba(X)

    def save(self, model_dir):
        joblib.dump(self.model, str(model_dir / "model.joblib"))

    def load(self, model_dir):
        self.model = joblib.load(str(model_dir / "model.joblib"))
