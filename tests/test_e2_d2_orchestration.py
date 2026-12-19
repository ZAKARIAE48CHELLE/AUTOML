import sys
from pathlib import Path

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


def test_d2_rejects_direct_training_and_tuning_without_e4_token(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("E4_SERVICE_TOKEN", "test-e4-secret")
    svc = load_service("e2-training-service", tmp_path / "e2_d2.db", monkeypatch)

    payload = {
        "project_id": "p_d2",
        "model_id": "random_forest",
        "task": "classification",
        "primary_metric": "f1",
        "split_id": "split_01",
    }

    with TestClient(svc.app) as client:
        # Missing token -> 403 FORBIDDEN_INTERNAL
        r_no_tok = client.post("/training/jobs", json=payload)
        assert r_no_tok.status_code == 403
        assert r_no_tok.json()["code"] == "FORBIDDEN_INTERNAL"

        r_tune_no_tok = client.post("/tuning/studies", json=payload)
        assert r_tune_no_tok.status_code == 403
        assert r_tune_no_tok.json()["code"] == "FORBIDDEN_INTERNAL"

        # Valid token but missing execution_ref / execution_id -> 403
        headers = {"Authorization": "Bearer test-e4-secret"}
        r_no_exec = client.post("/training/jobs", json=payload, headers=headers)
        assert r_no_exec.status_code == 403
        assert r_no_exec.json()["code"] == "FORBIDDEN_INTERNAL"

        # Valid token + execution_ref -> 200
        r_ok = client.post(
            "/training/jobs",
            json={**payload, "execution_ref": {"execution_id": "exec_123", "node_id": "n1", "attempt": 1}},
            headers=headers,
        )
        assert r_ok.status_code == 200
        job_id = r_ok.json()["id"]
        job = client.get(f"/training/jobs/{job_id}").json()
        assert job["status"] == "succeeded"
        run = client.get(f"/experiments/{job['run_id']}").json()
        assert run["execution_id"] == "exec_123"
