import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "tests"))

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service


def test_no_silent_fallback_for_unsupported_model(tmp_path, monkeypatch):
    load_service("e2-training-service", tmp_path / "e2_fallback.db", monkeypatch)
    from app.engine.trainer import get_estimator

    with pytest.raises(ValueError, match="Unsupported model_id"):
        get_estimator("totally_unknown_model", task="classification")


def test_catalog_enabled_models_smoke_clustering_anomaly_and_cv(tmp_path, monkeypatch):
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("GATE_DL_OPEN", "true")

    svc = load_service("e2-training-service", tmp_path / "e2_step3.db", monkeypatch)

    with TestClient(svc.app) as client:
        catalog = client.get("/models/catalog").json()
        enabled_models = [m for m in catalog if not m.get("disabled")]
        assert len(enabled_models) >= 15

        # Smoke test every enabled model in catalog
        for m in enabled_models:
            model_id = m["id"]
            task = m["task"][0]
            if task == "clustering":
                primary_metric = "silhouette"
            elif task == "anomaly_detection":
                primary_metric = "outlier_rate"
            elif task == "regression":
                primary_metric = "rmse"
            else:
                primary_metric = "f1"

            params = {"epochs": 2, "hidden_layers": "16,8"} if model_id == "mlp" else {}
            res = client.post("/training/jobs", json={
                "project_id": "p_step3",
                "model_id": model_id,
                "task": task,
                "primary_metric": primary_metric,
                "split_id": "split_01",
                "preprocess_spec_id": "prep_01",
                "seed": 42,
                "params": params,
            })
            assert res.status_code == 200, f"{model_id} ({task}) failed: {res.text}"
            job = client.get(f"/training/jobs/{res.json()['id']}").json()
            assert job["status"] == "succeeded"
            assert job["run_id"] is not None

            if task == "clustering":
                # DBSCAN on random blobs may form <2 clusters depending on eps, others always produce metrics
                if model_id != "dbscan":
                    assert "silhouette" in job["metrics"]
                    assert "davies_bouldin" in job["metrics"]
                    assert "calinski_harabasz" in job["metrics"]
            elif task == "anomaly_detection":
                assert "outlier_rate" in job["metrics"]
                assert "inlier_rate" in job["metrics"]

        # Cross-validation test (cv_folds=5 populates metrics_std on ExperimentRun)
        cv_res = client.post("/training/jobs", json={
            "project_id": "p_step3_cv",
            "model_id": "logistic_regression",
            "task": "classification",
            "primary_metric": "f1",
            "split_id": "split_01",
            "preprocess_spec_id": "prep_01",
            "seed": 42,
            "params": {"cv_folds": 5, "max_iter": 200},
        })
        assert cv_res.status_code == 200, cv_res.text
        cv_run_id = client.get(f"/training/jobs/{cv_res.json()['id']}").json()["run_id"]
        run_detail = client.get(f"/experiments/{cv_run_id}").json()
        assert run_detail["metrics_std"] is not None
        assert "f1" in run_detail["metrics_std"]

        # DAG eval-compare protocol_hash guard
        r1 = client.post("/training/jobs", json={
            "project_id": "p_cmp",
            "model_id": "logistic_regression",
            "task": "classification",
            "primary_metric": "f1",
            "split_id": "split_A",
            "preprocess_spec_id": "prep_01",
            "seed": 42,
            "params": {},
        }).json()["id"]
        r2 = client.post("/training/jobs", json={
            "project_id": "p_cmp",
            "model_id": "random_forest",
            "task": "classification",
            "primary_metric": "f1",
            "split_id": "split_B",
            "preprocess_spec_id": "prep_01",
            "seed": 42,
            "params": {"n_estimators": 10},
        }).json()["id"]

        r1, r2 = (client.get(f"/training/jobs/{j}").json()["run_id"] for j in (r1, r2))

        cmp_res = client.post("/internal/nodes/eval-compare", json={
            "execution_id": "exec_cmp",
            "node_id": "cmp_1",
            "project_id": "p_cmp",
            "params": {},
            "inputs": {"run_ids": [r1, r2]},
        })
        assert cmp_res.status_code == 200
        cmp_data = cmp_res.json()
        assert cmp_data["status"] == "failed"
        assert "PROTOCOL_MISMATCH" in (cmp_data.get("error") or "")
