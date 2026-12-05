"""Unit and API tests for E2 evaluation metrics (classification, regression, clustering, HPO)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service

_METRICS_PATH = ROOT / "services" / "e2-training-service" / "app" / "engine" / "metrics.py"
_spec = importlib.util.spec_from_file_location("e2_metrics", _METRICS_PATH)
metrics_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metrics_mod)


def test_classification_metrics_binary_and_multiclass():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    y_prob = np.array([
        [0.9, 0.1],
        [0.4, 0.6],
        [0.2, 0.8],
        [0.1, 0.9],
        [0.8, 0.2],
        [0.6, 0.4],
    ])
    res = metrics_mod.compute_classification_metrics(y_true, y_pred, y_prob)
    expected_keys = {
        "accuracy", "balanced_accuracy", "precision", "recall",
        "f1", "f1_macro", "roc_auc", "pr_auc", "brier_score", "log_loss",
    }
    assert expected_keys <= set(res)
    assert 0.0 <= res["balanced_accuracy"] <= 1.0
    assert 0.0 <= res["pr_auc"] <= 1.0
    assert 0.0 <= res["brier_score"] <= 1.0
    assert res["log_loss"] >= 0.0

    y_true_mc = np.array([0, 1, 2, 0, 1, 2])
    y_pred_mc = np.array([0, 1, 1, 0, 2, 2])
    y_prob_mc = np.array([
        [0.8, 0.1, 0.1],
        [0.1, 0.7, 0.2],
        [0.1, 0.6, 0.3],
        [0.7, 0.2, 0.1],
        [0.2, 0.3, 0.5],
        [0.1, 0.2, 0.7],
    ])
    res_mc = metrics_mod.compute_classification_metrics(y_true_mc, y_pred_mc, y_prob_mc)
    assert {"accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "pr_auc", "log_loss"} <= set(res_mc)
    assert "brier_score" not in res_mc


def test_regression_and_clustering_metrics():
    y_true = np.array([10.0, 20.0, 0.0, 40.0])
    y_pred = np.array([12.0, 18.0, 1.0, 38.0])
    reg = metrics_mod.compute_regression_metrics(y_true, y_pred)
    assert {"rmse", "mae", "r2", "mse", "mape", "smape"} == set(reg)
    assert reg["mape"] >= 0.0
    assert 0.0 <= reg["smape"] <= 200.0

    X = np.array([[0.0, 0.0], [0.1, 0.1], [5.0, 5.0], [5.1, 5.1], [9.9, 9.9]])
    labels = np.array([0, 0, 1, 1, -1])
    clu = metrics_mod.compute_clustering_metrics(X, labels)
    assert {"silhouette", "davies_bouldin", "calinski_harabasz"} == set(clu)
    assert clu["silhouette"] > 0.5

    assert metrics_mod.compute_clustering_metrics(X, np.array([0, 0, 0, 0, 0])) == {}


def test_e2_validate_and_train_with_new_metrics(tmp_path, monkeypatch):
    svc = load_service("e2-training-service", tmp_path / "e2_metrics.db", monkeypatch)
    with TestClient(svc.app) as client:
        for task, metric in [("classification", "pr_auc"), ("classification", "f1_macro"), ("regression", "mape")]:
            v_res = client.post("/training/validate", json={
                "split_id": "split_01",
                "preprocess_spec_id": "prep_01",
                "model_id": "random_forest",
                "task": task,
                "primary_metric": metric,
                "params": {"n_estimators": 20},
            })
            assert v_res.status_code == 200
            assert v_res.json()["status"] == "ok"

        job_clf = client.post("/training/jobs", json={
            "project_id": "p_metrics",
            "model_id": "random_forest",
            "task": "classification",
            "primary_metric": "pr_auc",
            "split_id": "split_01",
            "preprocess_spec_id": "prep_01",
            "params": {"n_estimators": 20},
        })
        assert job_clf.status_code == 200
        m_clf = client.get(f"/training/jobs/{job_clf.json()['id']}").json()["metrics"]
        assert {"f1_macro", "balanced_accuracy", "pr_auc", "brier_score", "log_loss"} <= set(m_clf)

        job_reg = client.post("/training/jobs", json={
            "project_id": "p_metrics",
            "model_id": "ridge",
            "task": "regression",
            "primary_metric": "mape",
            "split_id": "split_01",
            "preprocess_spec_id": "prep_01",
            "params": {},
        })
        assert job_reg.status_code == 200
        m_reg = client.get(f"/training/jobs/{job_reg.json()['id']}").json()["metrics"]
        assert {"mape", "smape", "mse", "rmse", "mae", "r2"} <= set(m_reg)
