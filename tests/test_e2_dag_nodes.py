"""Tests for E2 DAG node handlers called by E4 Orchestrator."""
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


def test_e2_dag_pipeline_execution(tmp_path, monkeypatch):
    """Simulates an entire E4 DAG workflow execution across all 5 E2 internal nodes."""
    svc = load_service("e2-training-service", tmp_path / "e2_dag.db", monkeypatch)
    with TestClient(svc.app) as client:
        # 1. train.model node
        req_train = {
            "node_id": "node_train_1",
            "project_id": "proj_churn",
            "execution_id": "exec_dag_001",
            "workflow_version_id": "wf_v1",
            "inputs": {
                "split_id": "split_01",
                "preprocess_spec_id": "prep_01"
            },
            "params": {
                "model_id": "random_forest",
                "task": "classification",
                "primary_metric": "f1",
                "seed": 42,
                "params": {"n_estimators": 10, "max_depth": 3}
            }
        }
        res_train = client.post("/internal/nodes/train-model", json=req_train)
        assert res_train.status_code == 200, res_train.text
        data_train = res_train.json()
        assert data_train["status"] == "succeeded"
        assert data_train["node_id"] == "node_train_1"
        run_1_id = data_train["output"]["run_id"]
        assert run_1_id.startswith("run_")
        assert "f1" in data_train["output"]["metrics"]

        # 2. train.tune node
        req_tune = {
            "node_id": "node_tune_1",
            "project_id": "proj_churn",
            "execution_id": "exec_dag_001",
            "workflow_version_id": "wf_v1",
            "inputs": {
                "split_id": "split_01",
                "preprocess_spec_id": "prep_01"
            },
            "params": {
                "model_id": "gradient_boosting",
                "task": "classification",
                "primary_metric": "f1",
                "n_trials": 3,
                "seed": 42
            }
        }
        res_tune = client.post("/internal/nodes/train-tune", json=req_tune)
        assert res_tune.status_code == 200, res_tune.text
        data_tune = res_tune.json()
        assert data_tune["status"] == "succeeded"
        best_run_id = data_tune["output"]["best_run_id"]
        assert best_run_id.startswith("run_")

        # 3. eval.compare node
        req_compare = {
            "node_id": "node_eval_comp",
            "project_id": "proj_churn",
            "execution_id": "exec_dag_001",
            "inputs": {
                "run_ids": [run_1_id, best_run_id]
            },
            "params": {}
        }
        res_comp = client.post("/internal/nodes/eval-compare", json=req_compare)
        assert res_comp.status_code == 200, res_comp.text
        data_comp = res_comp.json()
        assert data_comp["status"] == "succeeded"
        assert len(data_comp["output"]["entries"]) == 2
        winning_run_id = data_comp["output"]["best_run_id"]

        # 4. eval.final_test node
        req_test = {
            "node_id": "node_eval_test",
            "project_id": "proj_churn",
            "execution_id": "exec_dag_001",
            "inputs": {
                "run_id": winning_run_id
            },
            "params": {}
        }
        res_test = client.post("/internal/nodes/eval-final-test", json=req_test)
        assert res_test.status_code == 200, res_test.text
        data_test = res_test.json()
        assert data_test["status"] == "succeeded"
        assert data_test["output"]["test_evaluated"] is True
        assert "f1" in data_test["output"]["test_metrics"]

        # 5. model.register node
        req_reg = {
            "node_id": "node_register",
            "project_id": "proj_churn",
            "execution_id": "exec_dag_001",
            "workflow_version_id": "wf_v1",
            "inputs": {
                "run_id": winning_run_id
            },
            "params": {
                "name": "Customer Churn Classifier",
                "alias": "candidate"
            }
        }
        res_reg = client.post("/internal/nodes/model-register", json=req_reg)
        assert res_reg.status_code == 200, res_reg.text
        data_reg = res_reg.json()
        assert data_reg["status"] == "succeeded"
        assert data_reg["output"]["name"] == "Customer Churn Classifier"
        assert data_reg["output"]["version"] == 1
        assert data_reg["output"]["alias"] == "candidate"

        # Verify inference works on newly registered model!
        res_inf = client.post("/inference/predict", json={
            "model_version_id": data_reg["output"]["model_version_id"],
            "inputs": [{"x1": 0.5, "x2": 1.2, "x3": -0.8, "x4": 0.3, "x5": 1.0, "x6": 0.2}]
        })
        assert res_inf.status_code == 200, res_inf.text
        inf_data = res_inf.json()
        assert len(inf_data["predictions"]) == 1
        assert inf_data["probabilities"] is not None
