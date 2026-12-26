"""GET /training/jobs and GET /experiments: newest first (the page only shows the first jobs)."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_microservices import load_service  # noqa: E402

DAYS = (3, 1, 4, 2, 5)


def test_jobs_and_runs_come_newest_first(tmp_path, monkeypatch):
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)
    with TestClient(svc.app) as c:
        with svc.SessionLocal() as db:
            for d in DAYS:
                at = f"2026-12-0{d}T10:00:00.123456+00:00"
                db.add(svc.TrainingJobModel(id=f"job_{d}", project_id="p_order", model_id="random_forest", status="succeeded",
                                            progress=1.0, created_at=at))
                db.add(svc.ExperimentRunModel(id=f"run_{d}", project_id="p_order", name="r", model_id="random_forest", config_hash="c",
                                              protocol_hash="p", split_id="s", preprocess_spec_id="x", primary_metric="f1", params={},
                                              metrics={"f1": 0.5}, artifacts=[], created_at=at))
            db.commit()
        jobs = c.get("/training/jobs", params={"project_id": "p_order"}).json()
        runs = c.get("/experiments", params={"project_id": "p_order"}).json()
    assert [j["id"] for j in jobs] == ["job_5", "job_4", "job_3", "job_2", "job_1"]
    assert [r["id"] for r in runs] == ["run_5", "run_4", "run_3", "run_2", "run_1"]
