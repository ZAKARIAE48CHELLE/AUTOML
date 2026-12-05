"""Tests for Step 2: Real-Time Inference, Auto Input Schema Persistence, and DL Artifact Loading."""
import os
import subprocess
import sys
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_REPO_ROOT = Path(__file__).resolve().parents[1]
_E2_ROOT = _REPO_ROOT / "services" / "e2-training-service"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "tests"))

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service


def test_wide_dataset_auto_schema_and_warnings(tmp_path, monkeypatch):
    """Train a 10-column Pipeline, auto-persist input_schema on register, and verify /inference/predict."""
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("GATE_DL_OPEN", "true")

    svc = load_service("e2-training-service", tmp_path / "e2_wide.db", monkeypatch)

    # Clear inference cache between tests
    from app.inference import engine as inf_engine
    inf_engine._MODEL_CACHE.clear()

    rng = np.random.default_rng(42)
    n_rows = 40
    df = pd.DataFrame({
        "num_1": rng.normal(10, 2, n_rows),
        "num_2": rng.normal(50, 5, n_rows),
        "num_3": rng.uniform(0, 1, n_rows),
        "num_4": rng.integers(1, 100, n_rows).astype(float),
        "num_5": rng.normal(0, 1, n_rows),
        "num_6": rng.uniform(10, 20, n_rows),
        "num_7": rng.normal(5, 1, n_rows),
        "cat_city": rng.choice(["Paris", "Lyon", "Marseille"], n_rows),
        "cat_plan": rng.choice(["basic", "pro", "enterprise"], n_rows),
        "cat_channel": rng.choice(["web", "mobile"], n_rows),
    })
    y = np.where((df["num_1"] > 10) & (df["cat_city"] == "Paris"), "Yes", "No")

    num_cols = [f"num_{i}" for i in range(1, 8)]
    cat_cols = ["cat_city", "cat_plan", "cat_channel"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )
    pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=15, random_state=42)),
    ])
    pipe.fit(df, y)

    run_id = f"run_wide_{uuid.uuid4().hex[:6]}"
    art_name = f"{run_id}_random_forest.joblib"
    joblib.dump(pipe, artifacts_dir / art_name)

    import app.database as db_mod
    import app.models as models_mod
    with TestClient(svc.app) as client:
        session = db_mod.SessionLocal()
        try:
            run = models_mod.ExperimentRunModel(
                id=run_id,
                project_id="p_wide",
                name="Wide 10-Col Run",
                model_id="random_forest",
                config_hash="cfg_wide",
                protocol_hash="proto_wide",
                split_id="split_01",
                preprocess_spec_id="prep_01",
                primary_metric="f1",
                params={"n_estimators": 15},
                metrics={"f1": 0.9},
                test_evaluated=True,
                artifacts=[{"name": art_name, "kind": "joblib", "checksum": "sha256:test"}],
                mlflow_run_id="mlf_wide",
                duration_s=0.1,
                seed=42,
                created_at="2026-12-02T19:00:00Z",
            )
            session.add(run)
            session.commit()
        finally:
            session.close()

        # 1. Register WITHOUT passing input_schema -> must auto-persist all 10 columns
        reg_res = client.post("/models/register", json={
            "project_id": "p_wide",
            "run_id": run_id,
            "name": "Wide Pipeline Model",
            "alias": "production",
        })
        assert reg_res.status_code == 200, reg_res.text
        reg_data = reg_res.json()
        assert reg_data["input_schema"] is not None
        assert len(reg_data["input_schema"]) == 10
        assert [c["name"] for c in reg_data["input_schema"]] == list(df.columns)

        mv_id = reg_data["id"]

        # 2. Predict with all 10 columns (no truncation!)
        record = {
            "num_1": 12.5, "num_2": 48.0, "num_3": 0.7, "num_4": 42.0,
            "num_5": 0.2, "num_6": 15.0, "num_7": 4.9,
            "cat_city": "Paris", "cat_plan": "pro", "cat_channel": "web",
        }
        pred_res = client.post("/inference/predict", json={
            "model_version_id": mv_id,
            "records": [record],
        })
        assert pred_res.status_code == 200, pred_res.text
        pred_data = pred_res.json()
        assert pred_data["predictions"][0] in ("Yes", "No")
        assert pred_data["probabilities"] is not None
        assert pred_data["schema_warnings"] == []

        # 3. Schema warnings: missing column + extra column + unseen category
        bad_record = {
            "num_1": 12.5,
            "num_3": 0.7, "num_4": 42.0, "num_5": 0.2, "num_6": 15.0, "num_7": 4.9,
            "cat_city": "Bordeaux",
            "cat_plan": "pro", "cat_channel": "web",
            "unexpected_col": 999,
        }
        warn_res = client.post("/inference/predict", json={
            "model_version_id": mv_id,
            "records": [bad_record],
        })
        assert warn_res.status_code == 200, warn_res.text
        warn_data = warn_res.json()
        assert len(warn_data["predictions"]) == 1
        warnings_joined = " ".join(warn_data["schema_warnings"])
        assert "unexpected_col" in warnings_joined
        assert "Bordeaux" in warnings_joined


def test_dl_mlp_inference_with_records(tmp_path, monkeypatch):
    """With GATE_DL_OPEN=true, train and register mlp, then predict with real records."""
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("GATE_DL_OPEN", "true")

    svc = load_service("e2-training-service", tmp_path / "e2_dl_inf.db", monkeypatch)

    from app.inference import engine as inf_engine
    inf_engine._MODEL_CACHE.clear()

    with TestClient(svc.app) as client:
        train_res = client.post("/training/jobs", json={
            "project_id": "p_dl_inf",
            "model_id": "mlp",
            "task": "classification",
            "primary_metric": "f1",
            "split_id": "split_01",
            "preprocess_spec_id": "prep_01",
            "seed": 42,
            "params": {"epochs": 5, "hidden_layers": "32,16"},
        })
        assert train_res.status_code == 200, train_res.text
        run_id = client.get(f"/training/jobs/{train_res.json()['id']}").json()["run_id"]

        reg_res = client.post("/models/register", json={
            "project_id": "p_dl_inf",
            "run_id": run_id,
            "name": "MLP Inference Model",
            "alias": "candidate",
        })
        assert reg_res.status_code == 200, reg_res.text
        reg_data = reg_res.json()
        assert reg_data["input_schema"] is not None
        n_cols = len(reg_data["input_schema"])

        record = {f"f{i}": float(i) * 0.1 for i in range(n_cols)}
        pred_res = client.post("/inference/predict", json={
            "model_version_id": reg_data["id"],
            "records": [record],
        })
        assert pred_res.status_code == 200, pred_res.text
        pred_data = pred_res.json()
        assert len(pred_data["predictions"]) == 1
        assert pred_data["probabilities"] is not None


def test_process_restart_determinism():
    """Verify string feature preparation is 100% deterministic across separate Python processes."""
    code = (
        "import sys; sys.path.insert(0, r'" + str(_E2_ROOT) + "'); "
        "from app.inference.engine import validate_and_prepare_features; "
        "X, _ = validate_and_prepare_features("
        "[{'city': 'Paris', 'plan': 'enterprise', 'age': 35}], "
        "[{'name': 'city', 'dtype': 'category', 'nullable': False}, "
        "{'name': 'plan', 'dtype': 'category', 'nullable': False}, "
        "{'name': 'age', 'dtype': 'int', 'nullable': False}]); "
        "print(X.tolist())"
    )
    env1 = {**os.environ, "PYTHONHASHSEED": "101"}
    env2 = {**os.environ, "PYTHONHASHSEED": "9999"}
    out1 = subprocess.check_output([sys.executable, "-c", code], env=env1, text=True).strip()
    out2 = subprocess.check_output([sys.executable, "-c", code], env=env2, text=True).strip()
    assert out1 == out2
