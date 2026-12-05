"""E2 fixes asked by E4: real single-use final test, Idempotency-Key, cancel routes, PUT alias, schema repair."""
import sys
from pathlib import Path

import sqlalchemy as sa
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_microservices import load_service  # noqa: E402

def finished(c, posted) -> dict:
    """POST returns the queued job; TestClient runs the background training before returning, so GET is final."""
    assert posted.status_code == 200, posted.text
    assert posted.json()["status"] == "queued" and posted.json()["run_id"] is None
    return c.get(f"/training/jobs/{posted.json()['id']}").json()


JOB = {"project_id": "p_fix", "model_id": "random_forest", "task": "classification", "primary_metric": "f1",
       "split_id": "split_01", "preprocess_spec_id": "prep_01", "params": {"n_estimators": 20}}


def test_final_test_is_real_single_use_and_keeps_the_run_readable(tmp_path, monkeypatch):
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)
    with TestClient(svc.app) as c:
        run_id = finished(c, c.post("/training/jobs", json=JOB))["run_id"]
        r = c.post(f"/experiments/{run_id}/final-evaluation")
        assert r.status_code == 200, r.text
        run = r.json()
        assert run["test_evaluated"] is True
        assert all(isinstance(v, float) for v in run["test_metrics"].values()) and "f1" in run["test_metrics"]
        assert "split_evaluated" not in run["metrics"]  # validation metrics untouched
        assert c.get(f"/experiments/{run_id}").status_code == 200  # the run stays readable
        assert c.get("/experiments", params={"project_id": "p_fix"}).status_code == 200
        again = c.post(f"/experiments/{run_id}/final-evaluation")
        assert again.status_code == 409 and again.json()["code"] == "ALREADY_EVALUATED"


def test_idempotency_key_replays_instead_of_training_twice(tmp_path, monkeypatch):
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)
    with TestClient(svc.app) as c:
        h = {"Idempotency-Key": "exec_1:t0:1"}
        a = finished(c, c.post("/training/jobs", json=JOB, headers=h))
        b = c.post("/training/jobs", json=JOB, headers=h).json()  # replay: the job's current state, no new training
        assert a == b and b["status"] == "succeeded"
        assert len(c.get("/training/jobs", params={"project_id": "p_fix"}).json()) == 1
        assert c.post("/training/jobs", json=JOB).json()["id"] != a["id"]  # no key: a new job
        reused = c.post("/tuning/studies", json={**JOB, "n_trials": 2}, headers=h)
        assert reused.status_code == 409 and reused.json()["code"] == "IDEMPOTENCY_KEY_REUSED"


def test_cancel_routes_and_put_alias(tmp_path, monkeypatch):
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)
    with TestClient(svc.app) as c:
        job = finished(c, c.post("/training/jobs", json=JOB))
        done = c.post(f"/training/jobs/{job['id']}/cancel")
        assert done.status_code == 200 and done.json()["status"] == "succeeded"  # finished jobs are left as they are
        assert c.post("/training/jobs/nope/cancel").status_code == 404
        assert c.post("/tuning/studies/study_01/cancel").status_code == 200
        mv = c.post("/models/registry", json={"project_id": "p_fix", "run_id": job["run_id"], "name": "m"}).json()
        r = c.put(f"/models/registry/{mv['id']}/alias", json={"alias": "staging"})
        assert r.status_code == 200 and r.json()["alias"] == "staging"


def test_schema_repair_adds_missing_columns_to_an_old_table(tmp_path, monkeypatch):
    db = tmp_path / "old.db"
    old = sa.create_engine(f"sqlite:///{db.as_posix()}")
    with old.begin() as conn:  # training_jobs as an older E2 created it
        conn.execute(sa.text("CREATE TABLE training_jobs (id VARCHAR(64) PRIMARY KEY, project_id VARCHAR(64) NOT NULL, status VARCHAR(64))"))
        conn.execute(sa.text("INSERT INTO training_jobs (id, project_id, status) VALUES ('job_old', 'p_fix', 'succeeded')"))
    old.dispose()
    svc = load_service("e2-training-service", db, monkeypatch)
    with TestClient(svc.app) as c:  # startup repairs the table
        assert c.post("/training/jobs", json=JOB).status_code == 200
        assert c.get("/training/jobs", params={"project_id": "p_fix"}).status_code == 200  # old row still readable


def test_tuning_is_queued_then_finishes_in_the_background(tmp_path, monkeypatch):
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)
    with TestClient(svc.app) as c:
        r = c.post("/tuning/studies", json={**JOB, "n_trials": 2, "max_minutes": 1})
        assert r.status_code == 200 and r.json()["status"] == "queued" and r.json()["trials"] == []
        study = c.get(f"/tuning/studies/{r.json()['id']}").json()
        assert study["status"] == "succeeded" and len(study["trials"]) == 2 and study["run_id"]
        assert study["job"]["status"] == "succeeded"


def test_a_crash_in_the_background_marks_the_job_failed(tmp_path, monkeypatch):
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)

    def boom(**_):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(svc, "train_model", boom)
    with TestClient(svc.app) as c:
        posted = c.post("/training/jobs", json=JOB)
        assert posted.status_code == 200 and posted.json()["status"] == "queued"
        job = c.get(f"/training/jobs/{posted.json()['id']}").json()
        assert job["status"] == "failed" and job["error_code"] == "TRAINING_FAILED" and "out of memory" in job["message"]


def test_cancel_before_start_skips_training_and_restart_fails_lost_jobs(tmp_path, monkeypatch):
    svc = load_service("e2-training-service", tmp_path / "e2.db", monkeypatch)
    with TestClient(svc.app):
        with svc.SessionLocal() as db:
            db.add(svc._new_job(svc.TrainModelRequest(**JOB), "job_cancelled"))
            db.add(svc._new_job(svc.TrainModelRequest(**JOB), "job_lost"))
            db.commit()
            db.get(svc.TrainingJobModel, "job_cancelled").status = "cancelled"
            db.commit()
        svc._run_job("job_cancelled", svc.TrainModelRequest(**JOB), svc._train_job_body, "TRAINING_FAILED")
        with svc.SessionLocal() as db:
            j = db.get(svc.TrainingJobModel, "job_cancelled")
            assert j.status == "cancelled" and j.run_id is None
    with TestClient(svc.app) as c:  # restart: the queued job died with the old process
        lost = c.get("/training/jobs/job_lost").json()
        assert lost["status"] == "failed" and lost["error_code"] == "INTERRUPTED"


def test_old_timestamp_created_at_column_is_served_as_text(tmp_path, monkeypatch):
    db = tmp_path / "old_ts.db"
    old = sa.create_engine(f"sqlite:///{db.as_posix()}")
    with old.begin() as conn:  # an older E2 created training_jobs.created_at as TIMESTAMP
        conn.execute(sa.text("CREATE TABLE training_jobs (id VARCHAR(64) PRIMARY KEY, project_id VARCHAR(64) NOT NULL, "
                             "model_id VARCHAR(64), status VARCHAR(64), progress FLOAT, created_at TIMESTAMP)"))
    old.dispose()
    svc = load_service("e2-training-service", db, monkeypatch)
    real = svc._to_training_job

    def as_old_db(j):  # Postgres hands back a datetime for a TIMESTAMP column
        if isinstance(j.created_at, str):
            j.created_at = svc.datetime.datetime.fromisoformat(j.created_at)
        return real(j)

    monkeypatch.setattr(svc, "_to_training_job", as_old_db)
    with TestClient(svc.app) as c:
        r = c.post("/training/jobs", json=JOB)
        assert r.status_code == 200, r.text
        assert isinstance(r.json()["created_at"], str)
