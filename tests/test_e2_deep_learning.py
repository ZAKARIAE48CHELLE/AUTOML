"""Tests for Phase 9: Deep Learning Gate (GATE_DL_OPEN), PyTorch MLP, TabPFN & ONNX export."""
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
if str(root_dir / "tests") not in sys.path:
    sys.path.insert(0, str(root_dir / "tests"))

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service


def test_gate_dl_closed_by_default(tmp_path, monkeypatch):
    """Verifies that Deep Learning models are disabled when GATE_DL_OPEN is false."""
    monkeypatch.setenv("GATE_DL_OPEN", "false")
    svc = load_service("e2-training-service", tmp_path / "e2_dl_closed.db", monkeypatch)

    with TestClient(svc.app) as client:
        # 1. Catalog check
        res = client.get("/models/catalog")
        assert res.status_code == 200
        catalog = res.json()
        mlp_spec = next(m for m in catalog if m["id"] == "mlp")
        assert mlp_spec["disabled"] is True
        assert mlp_spec["deep_learning"] is True

        # 2. Validation check (fails with T_GATE_DL)
        val_res = client.post("/training/validate", json={
            "split_id": "split_01",
            "preprocess_spec_id": "prep_01",
            "model_id": "mlp",
            "task": "classification",
            "primary_metric": "f1",
            "params": {"epochs": 10}
        })
        assert val_res.status_code == 200
        val_data = val_res.json()
        assert val_data["status"] == "error"
        codes = {i["code"] for layer in val_data["layers"] for i in layer["issues"]}
        assert "T_GATE_DL" in codes

        # 3. Training job rejected with GATE_DL_CLOSED
        job_res = client.post("/training/jobs", json={
            "project_id": "p_test",
            "model_id": "mlp",
            "task": "classification",
            "primary_metric": "f1",
            "split_id": "split_01",
            "preprocess_spec_id": "prep_01",
            "params": {"epochs": 5}
        })
        assert job_res.status_code == 400
        assert job_res.json()["code"] == "GATE_DL_CLOSED"

        # 4. Internal DAG node train.model rejects cleanly
        node_res = client.post("/internal/nodes/train-model", json={
            "node_id": "node_mlp_closed",
            "project_id": "p_test",
            "execution_id": "exec_01",
            "inputs": {},
            "params": {"model_id": "mlp"}
        })
        assert node_res.status_code == 200
        node_data = node_res.json()
        assert node_data["status"] == "failed"
        assert "GATE_DL_OPEN=true" in node_data["error"]


def test_gate_dl_opened_and_pytorch_training(tmp_path, monkeypatch):
    """Verifies that Deep Learning models work end-to-end when GATE_DL_OPEN is true."""
    monkeypatch.setenv("GATE_DL_OPEN", "true")
    svc = load_service("e2-training-service", tmp_path / "e2_dl_open.db", monkeypatch)

    with TestClient(svc.app) as client:
        # 1. Catalog check
        res = client.get("/models/catalog")
        assert res.status_code == 200
        catalog = res.json()
        mlp_spec = next(m for m in catalog if m["id"] == "mlp")
        assert mlp_spec["disabled"] is False

        # 2. Validation check succeeds
        val_res = client.post("/training/validate", json={
            "split_id": "split_01",
            "preprocess_spec_id": "prep_01",
            "model_id": "mlp",
            "task": "classification",
            "primary_metric": "f1",
            "params": {"epochs": 5, "hidden_layers": "64,32"}
        })
        assert val_res.status_code == 200
        val_data = val_res.json()
        assert val_data["status"] == "ok"

        # 3. Train real PyTorch MLP model
        job_res = client.post("/training/jobs", json={
            "project_id": "p_mlp_proj",
            "model_id": "mlp",
            "task": "classification",
            "primary_metric": "f1",
            "split_id": "split_01",
            "preprocess_spec_id": "prep_01",
            "params": {"epochs": 6, "hidden_layers": "64,32"}
        })
        assert job_res.status_code == 200
        job_data = client.get(f"/training/jobs/{job_res.json()['id']}").json()  # training runs after the POST returns
        assert job_data["status"] == "succeeded"
        assert "f1" in job_data["metrics"]
        assert job_data["run_id"] is not None
        run_id = job_data["run_id"]

        # 4. Register trained PyTorch model
        reg_res = client.post("/models/register", json={
            "project_id": "p_mlp_proj",
            "run_id": run_id,
            "name": "Production PyTorch MLP",
            "alias": "candidate"
        })
        assert reg_res.status_code == 200
        reg_data = reg_res.json()
        model_version_id = reg_data["id"]

        # 5. Execute real-time inference on registered PyTorch model
        pred_res = client.post("/inference/predict", json={
            "model_version_id": model_version_id,
            "inputs": [{"f1": 0.5, "f2": 1.2, "f3": -0.4, "f4": 0.8, "f5": 1.1, "f6": 0.0}]
        })
        assert pred_res.status_code == 200
        pred_data = pred_res.json()
        assert len(pred_data["predictions"]) == 1
        assert pred_data["probabilities"] is not None


def test_dl_models_unit_and_onnx_export(tmp_path):
    """Direct unit test of dl_models estimators and ONNX / MOJO exporters."""
    import numpy as np
    from app.engine.dl_models import (
        PyTorchMLPClassifier,
        PyTorchMLPRegressor,
        TabPFNTabularEstimator,
        export_model_to_onnx,
        export_mojo_manifest,
    )

    X = np.random.randn(50, 4).astype(np.float32)
    y_clf = np.random.choice([0, 1], size=50)
    y_reg = np.random.randn(50).astype(np.float32)

    # 1. PyTorch Classifier
    clf = PyTorchMLPClassifier(hidden_layers="32,16", epochs=4, seed=42)
    clf.fit(X, y_clf)
    preds = clf.predict(X[:5])
    probs = clf.predict_proba(X[:5])
    assert len(preds) == 5
    assert probs.shape == (5, 2)

    # 2. ONNX Export
    onnx_file = tmp_path / "mlp.onnx"
    export_path = export_model_to_onnx(clf, input_dim=4, output_path=onnx_file)
    assert Path(export_path).exists()
    assert Path(export_path).stat().st_size > 0

    # 3. PyTorch Regressor
    reg = PyTorchMLPRegressor(hidden_layers="32,16", epochs=4, seed=42)
    reg.fit(X, y_reg)
    reg_preds = reg.predict(X[:5])
    assert len(reg_preds) == 5

    # 4. TabPFN Estimator (In-Context Foundation Model pattern)
    tabpfn = TabPFNTabularEstimator(seed=42)
    tabpfn.fit(X, y_clf)
    p_preds = tabpfn.predict(X[:5])
    p_probs = tabpfn.predict_proba(X[:5])
    assert len(p_preds) == 5
    assert p_probs.shape == (5, 2)

    # 5. MOJO Manifest Export
    mojo_file = tmp_path / "model.mojo"
    mojo_path = export_mojo_manifest("mlp", "1.0", {"f1": 0.88}, mojo_file)
    assert Path(mojo_path).exists()
