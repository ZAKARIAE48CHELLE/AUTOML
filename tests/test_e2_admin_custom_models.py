import sys
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in [str(_REPO_ROOT), str(_REPO_ROOT / "tests")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service


class _FakeAdminClient:
    def __init__(self, models):
        self._models = models

    def get(self, url, timeout=2.0):
        req = httpx.Request("GET", "http://admin/admin/catalog")
        return httpx.Response(200, request=req, json={"models": self._models, "tests": [], "metrics": [], "components": [], "llm_providers": []})


def test_e2_lists_validates_and_trains_admin_custom_model(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    e2_svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)

    from app import admin_catalog
    admin_catalog._client = _FakeAdminClient([
        {
            "id": "extra_trees",
            "version": "1.0",
            "family": "Ensembles",
            "label": "Extra Trees Custom",
            "task": ["classification", "regression"],
            "modality": "tabular",
            "params_schema": {
                "type": "object",
                "properties": {"n_estimators": {"type": "integer", "default": 25, "minimum": 5, "maximum": 500}},
            },
            "dependencies": ["scikit-learn>=1.5"],
            "determinism": "tolerance",
            "custom": True,
        }
    ])
    admin_catalog._state["at"] = 0.0

    with TestClient(e2_svc.app) as e2_client:
        cat = e2_client.get("/models/catalog").json()
        custom_items = [m for m in cat if m["id"] == "extra_trees"]
        assert len(custom_items) == 1
        assert custom_items[0]["disabled"] is False

        val = e2_client.post(
            "/training/validate",
            json={
                "split_id": "split_01",
                "preprocess_spec_id": "prep_01",
                "model_id": "extra_trees",
                "task": "classification",
                "primary_metric": "f1",
                "params": {"n_estimators": 20},
            },
        ).json()
        assert val["status"] == "ok", val

        job_r = e2_client.post(
            "/training/jobs",
            json={
                "project_id": "p_admin_custom",
                "split_id": "split_01",
                "preprocess_spec_id": "prep_01",
                "model_id": "extra_trees",
                "task": "classification",
                "primary_metric": "f1",
                "params": {"n_estimators": 20},
            },
        )
        assert job_r.status_code == 200, job_r.text
        job = e2_client.get(f"/training/jobs/{job_r.json()['id']}").json()
        assert job["status"] == "succeeded", job
        assert "f1" in job["metrics"]
