"""Anomaly detection: the optional label is only used to score the ranking, and the pipeline options reach the model."""
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "services" / "e2-training-service" / "app"))

from engine import trainer  # noqa: E402
from engine.hpo import run_optuna_study  # noqa: E402

RANKING = {"average_precision", "roc_auc", "precision_at_k"}
SCHEMA = [{"name": "amount", "dtype": "float"}, {"name": "km", "dtype": "float"}, {"name": "is_fraud", "dtype": "int"}]


def _csv(n, seed):
    rng = np.random.default_rng(seed)
    rows = [f"{rng.normal(60, 5):.2f},{rng.normal(5, 1):.2f},0" for _ in range(n - 4)]
    return "\n".join(["amount,km,is_fraud", *rows, *(f"{900 + i},{80 + i},1" for i in range(4))]) + "\n"


@pytest.fixture
def e1(monkeypatch):
    spec = {"target": "is_fraud"}

    def get(url, params=None, timeout=None):
        req = httpx.Request("GET", url)
        if url.endswith("/data"):
            return httpx.Response(200, request=req, text=_csv(*{"train": (120, 1), "validation": (40, 2), "test": (40, 3)}[params["part"]]))
        if "/splits/" in url:
            dist = [{"label": "0", "train": 0.967}, {"label": "1", "train": 0.033}] if spec.get("target") else []
            return httpx.Response(200, request=req, json={"id": "sp", "dataset_version_id": "dsv", "split_spec": spec, "target_distribution": dist})
        return httpx.Response(200, request=req, json={"schema": SCHEMA})

    monkeypatch.setenv("E1_SERVICE_URL", "http://e1")
    monkeypatch.setattr(httpx, "get", get)
    return spec


@pytest.mark.parametrize("model_id", ["isolation_forest", "local_outlier_factor", "one_class_svm"])
def test_labelled_anomalies_give_the_ranking_metrics(e1, model_id):
    X_tr, y_tr, X_va, y_va = trainer.load_train_val("sp", "anomaly_detection", 42)
    assert list(X_tr.columns) == ["amount", "km"] and y_va.sum() == 4   # the label is never a feature
    prep = trainer.build_split_preprocessor(trainer._fetch_split("sp"), None, None)
    res = trainer.train_model(model_id, X_tr, y_tr, X_va, y_va, "anomaly_detection", preprocessor=prep, precision_k=4)
    assert RANKING <= set(res["metrics"])
    if model_id == "isolation_forest":
        assert res["metrics"]["average_precision"] == res["metrics"]["precision_at_k"] == 1.0
        assert trainer.evaluate_on_test(res["estimator"], "anomaly_detection", 42, "sp")["precision_at_k"] == 1.0   # same k


def test_without_a_label_no_ranking_metric_is_invented(e1):
    e1.clear()
    X_tr, y_tr, X_va, y_va = trainer.load_train_val("sp", "anomaly_detection", 42)
    metrics = trainer.train_model("isolation_forest", X_tr, y_tr, X_va, y_va, "anomaly_detection")["metrics"]
    assert "outlier_rate" in metrics and not RANKING & set(metrics)
    with pytest.raises(ValueError, match="étiquette d'anomalie"):
        run_optuna_study("isolation_forest", {}, X_tr, y_tr, X_va, y_va, "anomaly_detection", "average_precision", n_trials=1)


def test_tuning_optimises_the_requested_metric(e1):
    X_tr, y_tr, X_va, y_va = trainer.load_train_val("sp", "anomaly_detection", 42)
    schema = {"properties": {"n_estimators": {"type": "integer", "minimum": 10, "maximum": 30}}}
    res = run_optuna_study("isolation_forest", schema, X_tr, y_tr, X_va, y_va, "anomaly_detection", "average_precision",
                           n_trials=2, fixed_params={"contamination": 0.05})
    assert res["best_value"] == 1.0


def test_the_expected_share_of_anomalies_reaches_the_model(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    try:
        from test_microservices import load_service
    except ImportError:
        from tests.test_microservices import load_service
    monkeypatch.delenv("E1_SERVICE_URL", raising=False)
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)
    job = {"project_id": "p_a", "model_id": "isolation_forest", "task": "anomaly_detection", "primary_metric": "average_precision",
           "split_id": "split_01", "preprocess_spec_id": "prep_01", "params": {"n_estimators": 20}}
    with TestClient(svc.app) as c:
        def flagged(contamination):
            j = c.post("/training/jobs", json={**job, "task_options": {"contamination": contamination, "k": 5}}).json()
            run = c.get(f"/experiments/{c.get('/training/jobs/' + j['id']).json()['run_id']}").json()
            assert run["params"]["contamination"] == contamination
            return run["metrics"]["outlier_rate"]
        assert flagged(0.02) < flagged(0.4)
