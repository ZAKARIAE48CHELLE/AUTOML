import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in [str(_REPO_ROOT), str(_REPO_ROOT / "tests"), str(_REPO_ROOT / "packages" / "prep" / "py")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service

from aistudio_prep import build_preprocessor


def test_e2_train_model_with_packages_prep_and_adaboost(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    load_service("e2-training-service", tmp_path / "e2_prep.db", monkeypatch)
    from app.engine.trainer import train_model

    rng = np.random.default_rng(42)
    n_tr, n_va = 40, 12
    X_train = pd.DataFrame({
        "num": np.where(rng.random(n_tr) < 0.2, np.nan, rng.normal(10, 2, size=n_tr)),
        "cat": rng.choice(["A", "B"], size=n_tr),
    })
    y_train = (X_train["cat"] == "A").astype(int).to_numpy()

    X_val = pd.DataFrame({
        "num": np.where(rng.random(n_va) < 0.2, np.nan, rng.normal(500, 2, size=n_va)),
        "cat": rng.choice(["A", "B", "UNSEEN"], size=n_va),
    })
    y_val = (X_val["cat"] == "A").astype(int).to_numpy()

    steps = [
        {"type": "impute_median", "columns": ["num"]},
        {"type": "standard_scale", "columns": ["num"]},
        {"type": "impute_most_frequent", "columns": ["cat"]},
        {"type": "onehot", "columns": ["cat"]},
    ]
    prep = build_preprocessor(steps, ["num", "cat"], {"num": "float", "cat": "category"})

    res = train_model(
        model_id="adaboost",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task="classification",
        params={"n_estimators": 20},
        seed=42,
        run_id="run_prep_test",
        cv_folds=3,
        preprocessor=prep,
    )

    assert "f1_macro" in res["metrics"]
    assert "balanced_accuracy" in res["metrics"]
    assert res["metrics_std"] is not None
    assert "f1_macro" in res["metrics_std"]

    loaded = joblib.load(res["artifact_path"])
    preds = loaded.predict(X_val)
    assert len(preds) == n_va


def test_confusion_matrix_keeps_a_class_missing_from_the_validation_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    load_service("e2-training-service", tmp_path / "e2_cm.db", monkeypatch)
    from app.engine.trainer import train_model

    X = pd.DataFrame({"a": [0.0, 1.0] * 10})
    y = np.array([0, 1] * 10)
    X_val, y_val = pd.DataFrame({"a": [0.0, 0.0]}), np.array([0, 0])  # only "no" rows
    res = train_model("logistic_regression", X, y, X_val, y_val, run_id="run_cm_test", class_labels=["no", "yes"])
    assert res["diagnostics"]["confusion_matrix"] == [[2, 0], [0, 0]]


def test_cross_validation_mean_goes_with_its_spread(tmp_path, monkeypatch):
    """Perfect on the validation rows, not on the folds: the spread belongs to the mean of the folds."""
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    load_service("e2-training-service", tmp_path / "e2_cv.db", monkeypatch)
    from app.engine.trainer import train_model

    X = pd.DataFrame({"a": [0.0, 1.0] * 15})
    y = np.array([0, 1] * 15)
    y[:3] = 1 - y[:3]  # three rows the model cannot get right
    X_val, y_val = pd.DataFrame({"a": [0.0, 1.0] * 5}), np.array([0, 1] * 5)
    res = train_model("logistic_regression", X, y, X_val, y_val, run_id="run_cv_test", cv_folds=5)
    assert res["metrics"]["accuracy"] == 1.0
    assert res["cv_metrics"]["accuracy"] == 0.9 and res["metrics_std"]["accuracy"] > 0
    no_cv = train_model("logistic_regression", X, y, X_val, y_val, run_id="run_nocv_test", cv_folds=1)
    assert no_cv["cv_metrics"] is None and no_cv["metrics_std"] is None
