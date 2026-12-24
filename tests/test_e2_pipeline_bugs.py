"""Regression tests: untrainable models, text pipelines, prediction labels and UTC timestamps in E2."""
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests", ROOT / "services" / "e2-training-service" / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_microservices import load_service  # noqa: E402
from engine import trainer  # noqa: E402
from inference import engine as inference  # noqa: E402


@pytest.mark.parametrize("model_id, task, metric", [
    ("arima", "forecasting", "mae"), ("als", "recommendation", "ndcg_at_k"), ("hog_svm", "image_classification", "accuracy")])
def test_model_without_training_code_is_refused_before_training(model_id, task, metric, tmp_path, monkeypatch):
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)
    with TestClient(svc.app) as c:
        rep = c.post("/training/validate", json={"split_id": "s", "preprocess_spec_id": "p", "model_id": model_id, "params": {},
                                                 "primary_metric": metric, "task": task}).json()
        assert rep["status"] == "error"
        assert "T_UNAVAILABLE" in [i["code"] for i in rep["layers"][0]["issues"]]
    with pytest.raises(Exception) as err:
        svc._check_model(model_id)
    assert err.value.status_code == 400


@pytest.mark.parametrize("model_id", ["logistic_regression", "linear_svm", "naive_bayes"])
def test_every_text_model_learns_from_a_text_column(model_id):
    texts = [f"{'excellent produit rapide' if i % 2 else 'horrible service lent'} commande {i}" for i in range(60)]
    X, y = pd.DataFrame({"review": texts}), np.array([i % 2 for i in range(60)])
    prep = trainer.build_preprocessor([{"type": "text_clean", "columns": ["review"]}, {"type": "tfidf", "columns": ["review"]}],
                                      ["review"], {"review": "text"})
    res = trainer.train_model(model_id, X[:40], y[:40], X[40:], y[40:], task="text_classification", preprocessor=prep,
                              run_id=f"run_text_{model_id}", class_labels=["neg", "pos"])
    assert res["metrics"]["accuracy"] == 1.0


@pytest.mark.parametrize("model_id, task", [("linear_regression", "regression"), ("isolation_forest", "anomaly_detection")])
def test_only_classifiers_return_class_names(model_id, task, monkeypatch):
    X = pd.DataFrame({"a": np.arange(40.0)})
    y = np.arange(40.0)
    res = trainer.train_model(model_id, X[:30], y[:30], X[30:], y[30:], task=task, run_id=f"run_lbl_{model_id}", class_labels=["0", "1"])
    assert not hasattr(res["estimator"], "_aistudio_classes")

    res["estimator"]._aistudio_classes = ["0", "1"]  # as saved by an older E2
    meta = type("Meta", (), {"input_schema": [{"name": "a", "dtype": "float"}]})()
    monkeypatch.setattr(inference, "get_model_from_registry", lambda db, mv: (res["estimator"], meta))
    out = inference.run_inference(None, inference.PredictRequest(model_version_id="mv", records=[{"a": 1.0}, {"a": 900.0}]))
    assert out.classes is None
    assert all(isinstance(p, (int, float)) for p in out.predictions)


def test_timestamps_always_carry_their_utc_offset(tmp_path, monkeypatch):
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)
    naive = datetime.datetime(2026, 12, 24, 10, 40)
    for value in (naive, "2026-12-24 10:40:00", "2026-12-24T10:40:00Z", "2026-12-24T10:40:00+00:00"):
        assert svc._utc_iso(value) == "2026-12-24T10:40:00+00:00"
    assert svc._utc_iso(None) is None
