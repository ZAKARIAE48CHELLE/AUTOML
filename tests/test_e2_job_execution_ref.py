"""A training or tuning job says which E4 execution asked for it: the job page links to it and can cancel it."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_microservices import load_service  # noqa: E402

REF = {"execution_id": "exec_ref_1", "node_id": "n4", "attempt": 2}
BODY = {"project_id": "p_ref", "model_id": "random_forest", "task": "classification", "primary_metric": "f1",
        "split_id": "split_01", "preprocess_spec_id": "prep_01"}


def test_jobs_return_their_execution_ref(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)
    monkeypatch.setattr(svc, "_run_job", lambda *a, **k: None)  # the reference is on the job from the start, no training needed
    with TestClient(svc.app) as c:
        job = c.post("/training/jobs", json={**BODY, "execution_ref": REF}).json()
        assert job["execution_ref"] == REF
        assert c.get(f"/training/jobs/{job['id']}").json()["execution_ref"] == REF
        study = c.post("/tuning/studies", json={**BODY, "n_trials": 1, "execution_ref": REF}).json()
        assert c.get(f"/training/jobs/{study['job_id']}").json()["execution_ref"] == REF
        alone = c.post("/training/jobs", json=BODY).json()   # no execution: the page then shows no link
        assert alone["execution_ref"] is None
