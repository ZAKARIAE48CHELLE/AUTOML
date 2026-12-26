import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in [str(_REPO_ROOT), str(_REPO_ROOT / "tests")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service


def _fake_churn_e1():
    schema = [
        {"name": "customer_id", "dtype": "int", "nullable": False},
        {"name": "age", "dtype": "int", "nullable": False},
        {"name": "spend", "dtype": "float", "nullable": False},
        {"name": "vip", "dtype": "bool", "nullable": False},
        {"name": "plan", "dtype": "category", "nullable": False},
        {"name": "city", "dtype": "string", "nullable": False},
        {"name": "churn", "dtype": "category", "nullable": False},
    ]
    # 30 rows: basic+Tanger/Casablanca with high spend or young+basic -> yes; pro+Rabat -> no
    train_rows = ["customer_id,age,spend,vip,plan,city,churn"]
    val_rows = ["customer_id,age,spend,vip,plan,city,churn"]
    test_rows = ["customer_id,age,spend,vip,plan,city,churn"]
    for i in range(40):
        cid = 1 + i
        is_yes = i % 2 == 0
        age = 30 + (i % 20)
        spend = 6000 if is_yes else 1200
        vip = 1 if (is_yes and i % 4 == 0) else 0
        plan = "basic" if is_yes else "pro"
        city = ("Tanger" if i % 4 == 0 else "Casablanca") if is_yes else "Rabat"
        label = "yes" if is_yes else "no"
        row = f"{cid},{age},{spend},{vip},{plan},{city},{label}"
        if i < 24:
            train_rows.append(row)
        elif i < 32:
            val_rows.append(row)
        else:
            test_rows.append(row)
    parts = {"train": "\n".join(train_rows) + "\n", "validation": "\n".join(val_rows) + "\n", "test": "\n".join(test_rows) + "\n"}
    steps = [
        {"type": "drop_columns", "columns": ["customer_id"]},
        {"type": "impute_median", "columns": ["age", "spend"]},
        {"type": "standard_scale", "columns": ["age", "spend"]},
        {"type": "onehot", "columns": ["plan", "city"]},
    ]

    def handler(url, params=None, timeout=None):
        req = httpx.Request("GET", url)
        if url.endswith("/splits/split_churn_e2e"):
            return httpx.Response(200, request=req, json={
                "id": "split_churn_e2e",
                "dataset_version_id": "dsv_churn_e2e",
                "split_spec": {"target": "churn", "cv_folds": 5},
                "target_distribution": [{"label": "no"}, {"label": "yes"}],
            })
        if url.endswith("/dataset-versions/dsv_churn_e2e"):
            return httpx.Response(200, request=req, json={"schema": schema})
        if url.endswith("/preprocessing/specs/prep_churn_e2e"):
            return httpx.Response(200, request=req, json={"id": "prep_churn_e2e", "steps": steps})
        if url.endswith("/splits/split_churn_e2e/data"):
            return httpx.Response(200, request=req, text=parts[params["part"]])
        return httpx.Response(404, request=req, json={"code": "NOT_FOUND"})

    return handler


def test_e2_plan_all_six_fixes(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("E1_SERVICE_URL", "http://e1")
    monkeypatch.setattr(httpx, "get", _fake_churn_e1())

    svc = load_service("e2-training-service", tmp_path / "e2_plan.db", monkeypatch)

    with TestClient(svc.app) as client:
        # Item 4: Reject unknown params at /training/validate
        bad_val = client.post("/training/validate", json={
            "split_id": "split_churn_e2e",
            "preprocess_spec_id": "prep_churn_e2e",
            "model_id": "adaboost",
            "task": "classification",
            "primary_metric": "f1",
            "params": {"C": 1},
        }).json()
        assert bad_val["status"] == "error", bad_val
        assert any(i["code"] == "T_PARAM" and "C" in i["message"] for i in bad_val["layers"][0]["issues"])

        # Train with workflow_version_id and cv_folds=5 from split_spec
        job_r = client.post("/training/jobs", json={
            "project_id": "p_e2e",
            "split_id": "split_churn_e2e",
            "preprocess_spec_id": "prep_churn_e2e",
            "model_id": "random_forest",
            "task": "classification",
            "primary_metric": "f1",
            "params": {"n_estimators": 20},
            "execution_ref": {"execution_id": "exec_e2e_1", "workflow_version_id": "wfv_e2e_1"},
        })
        assert job_r.status_code == 200, job_r.text
        job = client.get(f"/training/jobs/{job_r.json()['id']}").json()
        assert job["status"] == "succeeded", job
        run_id = job["run_id"]

        run = client.get(f"/experiments/{run_id}").json()
        # Item 3: workflow_version_id persisted on run
        assert run["workflow_version_id"] == "wfv_e2e_1"
        # Item 5: metrics_std populated from cv_folds=5
        assert run["metrics_std"] is not None and "f1" in run["metrics_std"]
        # ... with the mean it belongs to (the page put it beside the validation score: "1 ± 0.100")
        assert set(run["cv_metrics"]) == set(run["metrics_std"])
        # Item 6: confusion_matrix stored and exposed
        assert isinstance(run.get("confusion_matrix"), list) and len(run["confusion_matrix"]) == 2
        # ... with the label of each line, in the matrix order (the page showed "Classe 0 / Classe 1")
        assert run["class_labels"] == ["no", "yes"]

        # Register BEFORE final evaluation, then run final evaluation -> test_evaluated syncs
        reg = client.post("/models/registry", json={
            "project_id": "p_e2e",
            "run_id": run_id,
            "name": "classification-model",
        }).json()
        assert reg["workflow_version_id"] == "wfv_e2e_1"
        # Item 1: raw input_schema preserves category/string for plan and city
        by_col = {c["name"]: c["dtype"] for c in (reg["input_schema"] or [])}
        assert by_col.get("plan") in ("category", "string")
        assert by_col.get("city") in ("category", "string")

        # Final evaluation
        fe = client.post(f"/experiments/{run_id}/final-evaluation").json()
        assert fe["test_evaluated"] is True
        assert fe["test_metrics"]["f1_macro"] > 0.8

        # Registry reflects test_evaluated=True
        reg_after = client.get(f"/models/registry/{reg['id']}").json()
        assert reg_after["test_evaluated"] is True

        # Item 2: /inference/predict returns real class labels "yes"/"no"
        pred = client.post("/inference/predict", json={
            "model_version_id": reg["id"],
            "records": [
                {"customer_id": 101, "age": 30, "spend": 5000, "vip": 1, "plan": "basic", "city": "Tanger"},
                {"customer_id": 104, "age": 50, "spend": 7000, "vip": 0, "plan": "basic", "city": "Casablanca"},
                {"customer_id": 105, "age": 40, "spend": 1200, "vip": 0, "plan": "pro", "city": "Rabat"},
            ],
        }).json()
        assert pred["predictions"] == ["yes", "yes", "no"], pred
        assert pred["classes"] == ["no", "yes"]

        # Item 2b: Empty records should NOT return hardcoded ["No"]
        pred_empty = client.post("/inference/predict", json={"model_version_id": reg["id"], "records": []}).json()
        assert pred_empty["predictions"] == []
