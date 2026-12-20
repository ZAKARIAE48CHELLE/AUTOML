"""Mock E1/E2 internal endpoints for the E4 executor (solo demo and tests).

Same contract the executor's adapters call: service token, execution_ref on every creation, Idempotency-Key replay.
Jobs advance one step per GET (deterministic). Steer behaviour with POST /_mock/config:
  ticks          polls before a job finishes (default 2)
  fail_models    model_ids whose training job fails
  hold           jobs stay "running" until cancelled
  usage_factor   >1 makes jobs report more trials/minutes than requested (budget overrun)
  data_issues / training_issues   ValidationIssue dicts returned by /preprocessing/validate and /training/validate
  budget_caps    returned by GET /training/resources
Run as two containers (e1-mock, e2-mock) in docker-compose.mocks.yml.
"""
import hashlib
import os
import uuid
from typing import Any, Dict, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

TOKEN = os.getenv("E4_SERVICE_TOKEN", "dev-e4-service-token")
app = FastAPI(title="AI Studio - E1/E2 mocks for the E4 executor")

CONFIG: Dict[str, Any] = {"ticks": 2, "fail_models": [], "hold": False, "usage_factor": 1.0, "data_issues": [],
                          "training_issues": [], "budget_caps": {"trials": 100, "max_minutes": 60, "models": 10}}
JOBS: Dict[str, Dict[str, Any]] = {}
RUNS: Dict[str, Dict[str, Any]] = {}
REGISTRY: Dict[str, Dict[str, Any]] = {}
IDEM: Dict[str, Any] = {}
SPLITS: Dict[str, str] = {}  # split_id -> dataset_version_id
CALLS: list = []


@app.middleware("http")
async def log_calls(request: Request, call_next):
    CALLS.append({"method": request.method, "path": request.url.path, "idempotency_key": request.headers.get("idempotency-key")})
    return await call_next(request)


@app.exception_handler(HTTPException)
async def api_error(_: Request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else {"code": "ERROR", "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content=detail)


def guard(body: Dict[str, Any], authorization: Optional[str]) -> None:
    if authorization != f"Bearer {TOKEN}":
        raise HTTPException(401, {"code": "UNAUTHORIZED", "message": "Jeton de service E4 requis."})
    if not isinstance(body.get("execution_ref"), dict):
        raise HTTPException(422, {"code": "EXECUTION_REF_REQUIRED", "message": "execution_ref requis."})


def once(key: Optional[str], create):
    """Idempotency-Key replay: the same key returns the first response, nothing is created twice."""
    if key and key in IDEM:
        return IDEM[key]
    res = create()
    if key:
        IDEM[key] = res
    return res


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


# ------------------------------------------------------------------ control
@app.post("/_mock/config")
def set_config(cfg: Dict[str, Any]):
    CONFIG.update(cfg)
    return CONFIG


@app.get("/_mock/calls")
def calls():
    return CALLS


@app.get("/health/live")
def live():
    return {"status": "ok", "service": "e-mocks"}


# ------------------------------------------------------------------ E1
@app.get("/dataset-versions/{vid}")
def dataset_version(vid: str):
    schema = [{"name": "customer_id", "dtype": "string", "nullable": False}, {"name": "age", "dtype": "int", "nullable": True},
              {"name": "monthly_fee", "dtype": "float", "nullable": False}, {"name": "plan", "dtype": "category", "nullable": False},
              {"name": "churn", "dtype": "category", "nullable": False}]
    return {"id": vid, "project_id": "p_churn", "checksum": "sha256:" + hashlib.sha256(vid.encode()).hexdigest(), "schema": schema}


@app.post("/splits", status_code=201)
def create_split(body: Dict[str, Any], authorization: Optional[str] = Header(None), idempotency_key: Optional[str] = Header(None)):
    guard(body, authorization)
    # Same contract as E1 SplitCreate: params nested in split_spec.
    if not body.get("dataset_version_id") or not isinstance(body.get("split_spec"), dict):
        raise HTTPException(422, {"code": "VALIDATION_ERROR", "message": "Requête invalide.", "details": "body.split_spec : Field required"})

    def make():
        sid = _id("split")
        SPLITS[sid] = body["dataset_version_id"]
        return {"split_id": sid, "checksum": "sha256:mock"}
    return once(idempotency_key, make)


@app.get("/splits/{sid}")
def get_split(sid: str):
    if sid not in SPLITS:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": f"Split introuvable : {sid}"})
    return {"id": sid, "dataset_version_id": SPLITS[sid], "split_spec": {}}


@app.post("/preprocessing/specs", status_code=201)
def create_spec(body: Dict[str, Any], authorization: Optional[str] = Header(None), idempotency_key: Optional[str] = Header(None)):
    guard(body, authorization)
    # Same contract as E1 PreprocessSpecCreate: {dataset_version_id, spec: {steps}}.
    if not body.get("dataset_version_id") or not isinstance((body.get("spec") or {}).get("steps"), list):
        raise HTTPException(422, {"code": "VALIDATION_ERROR", "message": "Requête invalide.", "details": "body.spec.steps / dataset_version_id requis"})
    return once(idempotency_key, lambda: {"spec_id": _id("prep")})


# ------------------------------------------------------------------ E2 jobs
def _new_job(kind: str, body: Dict[str, Any]) -> Dict[str, Any]:
    jid = _id("job" if kind == "training" else "study")
    JOBS[jid] = {"id": jid, "kind": kind, "status": "queued", "polls": 0, "model_id": body.get("model_id"),
                 "metric": body.get("primary_metric"), "budget": body.get("budget") or {}}
    return {"job_id": jid, "study_id": jid, "status": "queued"}


def _job_status(jid: str) -> Dict[str, Any]:
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": f"Job introuvable : {jid}"})
    if job["status"] in ("queued", "running"):
        job["polls"] += 1
        progress = 0.5 if CONFIG["hold"] else min(1.0, job["polls"] / max(1, CONFIG["ticks"]))
        job.update(status="running", progress=progress)
        f, b = CONFIG["usage_factor"] * progress, job["budget"]
        job["usage"] = {"trials": round((b.get("trials") or 1) * f), "minutes": round((b.get("max_minutes") or 1) * f, 2)}
        if progress >= 1.0 and job["model_id"] in CONFIG["fail_models"]:
            job.update(status="failed", error={"code": "TRAINING_FAILED", "message": f"L'entraînement de {job['model_id']} a échoué.",
                                               "diagnostic": "Traceback (mock): ValueError: Input contains NaN"})
        elif progress >= 1.0:
            run_id = _id("run")
            RUNS[run_id] = {"id": run_id, "score": len(RUNS) + 1, "final": False, "metric": job["metric"] or "score"}
            job.update(status="succeeded", run_id=run_id, metrics={job["metric"] or "score": 0.8})
    return job


def _cancel(jid: str) -> Dict[str, Any]:
    job = JOBS.get(jid)  # not _job_status: a cancel must not advance the job
    if not job:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": f"Job introuvable : {jid}"})
    if job["status"] in ("queued", "running"):
        job["status"] = "cancelled"
    return job


# ------------------------------------------------------------------ validation layers (shared ValidationReport format)
def _report(layer: str, issues: list, authorization: Optional[str]) -> Dict[str, Any]:
    if authorization != f"Bearer {TOKEN}":
        raise HTTPException(401, {"code": "UNAUTHORIZED", "message": "Jeton de service E4 requis."})
    st = "error" if any(i.get("severity") == "error" for i in issues) else ("warning" if issues else "ok")
    return {"subject": {"kind": layer}, "content_hash": "sha256:mock", "status": st,
            "layers": [{"layer": layer, "status": st, "issues": issues}]}


@app.post("/preprocessing/validate")
def validate_preprocessing(body: Dict[str, Any], authorization: Optional[str] = Header(None)):
    return _report("data", CONFIG["data_issues"], authorization)


@app.post("/training/validate")
def validate_training(body: Dict[str, Any], authorization: Optional[str] = Header(None)):
    return _report("training", CONFIG["training_issues"], authorization)


@app.get("/training/resources")
def training_resources():
    return {"cpu": 8, "gpu": 1, "max_minutes": 120, "concurrency": 4, "budget_caps": CONFIG["budget_caps"]}


@app.post("/training/jobs", status_code=202)
def create_training(body: Dict[str, Any], authorization: Optional[str] = Header(None), idempotency_key: Optional[str] = Header(None)):
    guard(body, authorization)
    return once(idempotency_key, lambda: _new_job("training", body))


@app.get("/training/jobs/{jid}")
def get_training(jid: str):
    return _job_status(jid)


@app.post("/training/jobs/{jid}/cancel")
def cancel_training(jid: str):
    return _cancel(jid)


@app.post("/tuning/studies", status_code=202)
def create_study(body: Dict[str, Any], authorization: Optional[str] = Header(None), idempotency_key: Optional[str] = Header(None)):
    guard(body, authorization)
    return once(idempotency_key, lambda: _new_job("tuning", body))


@app.get("/tuning/studies/{jid}")
def get_study(jid: str):
    return _job_status(jid)


@app.post("/tuning/studies/{jid}/cancel")
def cancel_study(jid: str):
    return _cancel(jid)


# ------------------------------------------------------------------ E2 experiments & registry
@app.post("/experiments/compare")
def compare(body: Dict[str, Any], authorization: Optional[str] = Header(None), idempotency_key: Optional[str] = Header(None)):
    guard(body, authorization)
    run_ids = [r for r in body.get("run_ids", []) if r in RUNS]
    if len(run_ids) < body.get("min_succeeded", 1):
        raise HTTPException(422, {"code": "NOT_ENOUGH_RUNS", "message": "Pas assez de runs réussis à comparer."})
    # Same shape as E2 Leaderboard: no id, entries ranked best-first.
    ranked = sorted(run_ids, key=lambda r: RUNS[r]["score"], reverse=True)
    return once(idempotency_key, lambda: {"protocol_hash": "sha256:mock", "primary_metric": "accuracy", "direction": "maximize",
                                          "entries": [{"run_id": r, "rank": i, "metrics": {"accuracy": RUNS[r]["score"]}} for i, r in enumerate(ranked, 1)]})


@app.post("/experiments/{run_id}/final-evaluation")
def final_evaluation(run_id: str, body: Dict[str, Any], authorization: Optional[str] = Header(None),
                     idempotency_key: Optional[str] = Header(None)):
    guard(body, authorization)
    if idempotency_key in IDEM:
        return IDEM[idempotency_key]
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": f"Run introuvable : {run_id}"})
    if run["final"]:
        raise HTTPException(409, {"code": "FINAL_TEST_ALREADY_USED", "message": "Le jeu de test a déjà servi pour ce run."})
    run["final"] = True
    return once(idempotency_key, lambda: {"run_id": run_id, "test_metrics": {"score": 0.79}})


@app.post("/models/registry", status_code=201)
def register(body: Dict[str, Any], authorization: Optional[str] = Header(None), idempotency_key: Optional[str] = Header(None)):
    guard(body, authorization)

    def create():
        mv = _id("mv")
        REGISTRY[mv] = {"id": mv, "name": body.get("name"), "version": 1,
                        "test_evaluated": bool(RUNS.get(body.get("run_id"), {}).get("final"))}
        return {"model_version_id": mv}
    return once(idempotency_key, create)


@app.get("/models/registry/{mv}")
def registry_entry(mv: str):
    if mv not in REGISTRY:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": f"Version de modèle introuvable : {mv}"})
    return REGISTRY[mv]


@app.put("/models/registry/{mv}/alias")
def set_alias(mv: str, body: Dict[str, Any]):
    if mv not in REGISTRY:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": f"Version de modèle introuvable : {mv}"})
    REGISTRY[mv]["alias"] = body.get("alias")
    return REGISTRY[mv]


@app.get("/experiments/{run_id}")
def get_run(run_id: str):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": f"Run introuvable : {run_id}"})
    return {"id": run_id, "primary_metric": run["metric"], "metrics": {run["metric"]: 0.8}, "test_evaluated": run["final"]}
