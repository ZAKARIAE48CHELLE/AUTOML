"""TabPFN adapter, using the v2 weights on the CPU.

There is no model search: "fit" prepares the training rows as context. In the installed
version, the v2 weights download without a login. They are saved in runs/_models after
the first run.
"""
import os
import time

from lab.contracts import RUNS_DIR, LabError, write_json

MODELS = RUNS_DIR / "_models" / "tabpfn"
MODELS.mkdir(parents=True, exist_ok=True)
os.environ["TABPFN_MODEL_CACHE_DIR"] = str(MODELS)
os.environ["TABPFN_NO_BROWSER"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HOME"] = str(MODELS / "huggingface")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import OrdinalEncoder  # noqa: E402
from tabpfn import TabPFNClassifier, TabPFNRegressor  # noqa: E402
from tabpfn.constants import ModelVersion  # noqa: E402

from lab.evaluate import PRIMARY, check_predictions, score  # noqa: E402

MAX_FEATURES = 500
MAX_CLASSES = 10


class Adapter:
    def __init__(self, meta, controls, run_dir, log):
        self.meta, self.controls, self.run_dir, self.log = meta, controls, run_dir, log
        self.text = [f["name"] for f in meta["features"] if f["kind"] != "numeric"]
        self.encoder = self.model = self.context = None
        self.sizes = []
        self.ready_s = None
        torch.set_num_threads(controls["threads"])

    def _encode(self, X):
        data = X.copy()
        if self.text:
            data[self.text] = self.encoder.transform(X[self.text].fillna("(missing)"))
        return data.to_numpy(dtype=float)

    def _new_model(self, X, y):
        kind = TabPFNRegressor if self.meta["task"] == "regression" else TabPFNClassifier
        names = [f["name"] for f in self.meta["features"]]
        model = kind.create_default_for_version(
            ModelVersion.V2, device="cpu", n_estimators=self.controls["n_estimators"],
            random_state=self.controls["seed"],
            categorical_features_indices=[names.index(n) for n in self.text] or None)
        return model.fit(X, y)

    def _run(self, model, X):
        return model.predict(X) if self.meta["task"] == "regression" else model.predict_proba(X)

    def _sample(self, X, y, rows):
        if len(X) <= rows:
            return X, y
        stratify = None if self.meta["task"] == "regression" else y
        keep, _ = train_test_split(np.arange(len(X)), train_size=rows, random_state=self.controls["seed"],
                                   stratify=stratify)
        return X[keep], y[keep]

    def fit(self, X, y):
        c = self.controls
        if len(self.meta["features"]) > MAX_FEATURES:
            raise LabError("TabPFN v2 supports up to %d columns in the lab." % MAX_FEATURES)
        if self.meta["classes"] and len(self.meta["classes"]) > MAX_CLASSES:
            raise LabError("TabPFN v2 supports up to %d classes in the lab." % MAX_CLASSES)
        if self.text:
            self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            self.encoder.fit(X[self.text].fillna("(missing)"))
        data = self._encode(X)
        settings = {"model_version": "v2", "device": "cpu", "n_estimators": c["n_estimators"],
                    "context_rows": min(c["context_rows"], len(data)), "seed": c["seed"]}
        write_json(self.run_dir / "tabpfn_settings.json", settings)
        self.log.add("measured", "train", "TabPFN settings (the model's weights aren't retrained)", settings,
                     evidence="tabpfn_settings.json")

        if c["measure_context"]:
            self._measure_sizes(data, y)
        self.context = self._sample(data, y, c["context_rows"])
        if len(self.context[0]) < len(data):
            self.log.add("derived", "data", "Used %d of %d training rows as context"
                         % (len(self.context[0]), len(data)), evidence="tabpfn_settings.json",
                         rule="There are more training rows than the context_rows setting allows, so a "
                              "random sample was used.")
        start = time.perf_counter()
        self.model = self._new_model(*self.context)
        self.ready_s = time.perf_counter() - start
        self.log.add("measured", "train", "Loaded the model and prepared the context",
                     {"seconds": round(self.ready_s, 3), "context_rows": len(self.context[0])})

    def _measure_sizes(self, data, y):
        """Score several context sizes using only training rows kept aside for validation."""
        stratify = None if self.meta["task"] == "regression" else y
        rest, check = train_test_split(np.arange(len(data)), test_size=0.2, random_state=self.controls["seed"],
                                       stratify=stratify)
        check = check[:200]
        metric = PRIMARY[self.meta["task"]][0]
        largest = min(self.controls["context_rows"], len(rest))
        smallest = max(20, 2 * len(self.meta["classes"] or []))
        for rows in sorted({max(smallest, largest // 4), max(smallest, largest // 2), largest}):
            if rows > largest:
                continue
            cx, cy = self._sample(data[rest], y[rest], rows)
            start = time.perf_counter()
            pred = check_predictions(self._run(self._new_model(cx, cy), data[check]), len(check), self.meta)
            entry = {"context_rows": len(cx), "validation_rows": len(check), "metric": metric,
                     "score": score(y[check], pred, self.meta)[metric],
                     "seconds": time.perf_counter() - start}
            self.sizes.append(entry)
            self.log.add("measured", "context", "Tested a context of %d rows" % len(cx), entry,
                         evidence="trace.json")

    def collect_trace(self):
        return {
            "metric": PRIMARY[self.meta["task"]][0],
            "loss_meaning": "These scores are for learning. The lab doesn't use them to choose the context size.",
            "validation": ("up to 200 training rows kept aside" if self.sizes
                           else "not used (context size tests were off)"),
            "trials": [],
            "context_sizes": self.sizes,
            "final_model": {
                "name": "%s v2" % type(self.model).__name__,
                "description": "Pretrained transformer with %d context rows and %s estimator(s). Model loading and "
                               "context preparation took %.2f s."
                               % (len(self.context[0]), self.controls["n_estimators"], self.ready_s),
            },
            "not_available": ["There are no search trials, because TabPFN doesn't search for a model.",
                              "TabPFN doesn't explain individual predictions."],
        }

    def predict(self, X):
        return self._run(self.model, self._encode(X))

    def save(self, model_dir):
        # The context is all that's needed here: the pretrained weights are stored in runs/_models.
        joblib.dump({"encoder": self.encoder, "context": self.context}, str(model_dir / "context.joblib"))

    def load(self, model_dir):
        saved = joblib.load(str(model_dir / "context.joblib"))
        self.encoder, self.context = saved["encoder"], saved["context"]
        self.model = self._new_model(*self.context)
