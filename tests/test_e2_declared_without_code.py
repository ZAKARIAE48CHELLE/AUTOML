"""A model or a metric declared in Admin carries no code: when its id is not one E2 implements, say so.
Never train another algorithm under its name, nor rank runs on a metric nobody computes."""
import httpx
import pytest
from fastapi.testclient import TestClient

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service


class _Admin:
    def get(self, url, timeout=2.0):
        def model(id_):
            return {"id": id_, "version": "1.0", "family": "Perso", "label": id_, "task": ["classification"], "modality": "tabular",
                    "params_schema": {"type": "object", "properties": {}}, "dependencies": [], "determinism": "tolerance", "custom": True}
        metrics = [{"id": i, "label": i, "task": ["classification"], "direction": "maximize"} for i in ("jaccard", "ma_metrique")]
        return httpx.Response(200, request=httpx.Request("GET", "http://admin"), json={"models": [model("extra_trees"), model("mon_modele")], "metrics": metrics})


@pytest.fixture
def e2(tmp_path, monkeypatch):
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)
    from app import admin_catalog
    monkeypatch.setattr(admin_catalog, "_client", _Admin())
    admin_catalog._state["at"] = 0.0
    with TestClient(svc.app) as c:
        yield c
    admin_catalog._apply_metrics([])   # the shared contract goes back to its built-in metrics
    admin_catalog._state.update(at=0.0, models={})


JOB = {"project_id": "p", "split_id": "split_01", "preprocess_spec_id": "prep_01", "task": "classification", "primary_metric": "f1"}


def test_a_declared_model_without_code_is_refused_not_replaced(e2):
    assert {m["id"]: m["disabled"] for m in e2.get("/models/catalog").json() if m["id"] in ("extra_trees", "mon_modele")} == {"extra_trees": False, "mon_modele": True}
    val = e2.post("/training/validate", json={**JOB, "model_id": "mon_modele", "params": {}}).json()
    assert [i["code"] for i in val["layers"][0]["issues"]] == ["T_UNAVAILABLE"]
    r = e2.post("/training/jobs", json={**JOB, "model_id": "mon_modele"})
    assert r.status_code == 400 and r.json()["code"] == "MODEL_UNAVAILABLE" and "sans code" in r.json()["message"]


def test_a_declared_metric_without_a_calculation_cannot_rank(e2):
    def codes(metric):
        r = e2.post("/training/validate", json={**JOB, "model_id": "extra_trees", "primary_metric": metric, "params": {}}).json()
        return [i["code"] for i in r["layers"][0]["issues"]]
    assert codes("jaccard") == [] and codes("ma_metrique") == ["T_METRIC"]
