import datetime
import hashlib
import hmac
import json
import logging
import os
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException as StarletteHTTPException

# Setup sys.path to allow running directly (e.g. python main.py or VS Code Run button)
_CURRENT_DIR = Path(__file__).resolve().parent
_SERVICE_DIR = _CURRENT_DIR.parent
_REPO_ROOT = _SERVICE_DIR.parent.parent
for _p in [str(_CURRENT_DIR), str(_SERVICE_DIR), str(_REPO_ROOT / "packages" / "contracts" / "py")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from . import admin_catalog
    from .contracts import contracts
    from .database import SessionLocal, check_db_health, get_db, init_db
    from .engine import (
        calculate_config_hash,
        calculate_protocol_hash,
        evaluate_on_test,
        CUSTOM_IMPLEMENTED,
        EXTRA_METRICS,
        is_model_available,
        run_optuna_study,
        load_train_val,
        train_model,
    )
    from .engine.trainer import _fetch_split, build_split_preprocessor, get_split_metadata
    from .inference import get_model_from_registry, is_binary_classifier, run_inference
    from .inference.engine import _find_artifact_file, _load_artifact
    from .models import (
        ExperimentRunModel,
        IdempotencyKeyModel,
        ModelRegistryModel,
        StudyTrialModel,
        TrainingJobModel,
        TuningStudyModel,
    )
    from .nodes import (
        handle_eval_compare,
        handle_eval_final_test,
        handle_model_register,
        handle_train_model,
        handle_train_tune,
    )
    from .registry import register_model_version, update_model_alias
    from .schemas import (
        CompareRequest,
        ExperimentRun,
        Leaderboard,
        LeaderboardEntry,
        ModelAliasUpdateRequest,
        ModelThresholdUpdateRequest,
        RunUpdateRequest,
        ModelDetail,
        ModelRegisterRequest,
        ModelSpec,
        ModelVersion,
        NodeExecutionRequest,
        NodeExecutionResult,
        PredictRequest,
        PredictResult,
        Study,
        StudyTrial,
        TrainingJob,
        TrainingResources,
        TrainingValidateRequest,
        TrainModelRequest,
        TuneModelRequest,
        ValidationIssue,
        ValidationLayer,
        ValidationReport,
    )
    from .tracking import check_mlflow_health, log_training_run
except (ImportError, ValueError):
    import admin_catalog
    from contracts import contracts
    from database import SessionLocal, check_db_health, get_db, init_db
    from engine import (
        calculate_config_hash,
        calculate_protocol_hash,
        evaluate_on_test,
        CUSTOM_IMPLEMENTED,
        EXTRA_METRICS,
        is_model_available,
        run_optuna_study,
        load_train_val,
        train_model,
    )
    from engine.trainer import _fetch_split, build_split_preprocessor, get_split_metadata
    from inference import get_model_from_registry, is_binary_classifier, run_inference
    from inference.engine import _find_artifact_file, _load_artifact
    from models import (
        ExperimentRunModel,
        IdempotencyKeyModel,
        ModelRegistryModel,
        StudyTrialModel,
        TrainingJobModel,
        TuningStudyModel,
    )
    from nodes import (
        handle_eval_compare,
        handle_eval_final_test,
        handle_model_register,
        handle_train_model,
        handle_train_tune,
    )
    from registry import register_model_version, update_model_alias
    from schemas import (
        CompareRequest,
        ExperimentRun,
        Leaderboard,
        LeaderboardEntry,
        ModelAliasUpdateRequest,
        ModelThresholdUpdateRequest,
        RunUpdateRequest,
        ModelDetail,
        ModelRegisterRequest,
        ModelSpec,
        ModelVersion,
        NodeExecutionRequest,
        NodeExecutionResult,
        PredictRequest,
        PredictResult,
        Study,
        StudyTrial,
        TrainingJob,
        TrainingResources,
        TrainingValidateRequest,
        TrainModelRequest,
        TuneModelRequest,
        ValidationIssue,
        ValidationLayer,
        ValidationReport,
    )
    from tracking import check_mlflow_health, log_training_run

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    _fail_interrupted_jobs()
    yield

app = FastAPI(
    title="AI Studio - E2 Model Training Service",
    description="Microservice responsible for model catalog, training, Optuna tuning, experiment tracking, and inference",
    version="1.0.0",
    lifespan=lifespan
)

logger = logging.getLogger(__name__)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Uniform ApiError responses: {code, message, details, request_id}
_DEFAULT_CODES = {400: "BAD_REQUEST", 401: "UNAUTHORIZED", 403: "FORBIDDEN", 404: "NOT_FOUND",
                  405: "METHOD_NOT_ALLOWED", 409: "CONFLICT", 422: "VALIDATION_ERROR"}


def _rid() -> str:
    return f"req_{uuid.uuid4().hex[:8]}"


def api_error(status_code: int, code: str, message: str, details: Any = None) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message, "details": details})


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    if isinstance(exc.detail, dict) and "code" in exc.detail:
        body = {"code": exc.detail["code"], "message": exc.detail.get("message", ""), "details": exc.detail.get("details")}
    else:
        body = {"code": _DEFAULT_CODES.get(exc.status_code, "ERROR"), "message": str(exc.detail), "details": None}
    return JSONResponse(status_code=exc.status_code, content={**body, "request_id": _rid()}, headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"code": "VALIDATION_ERROR", "message": "Requête invalide.",
                                                  "details": {"errors": errors}, "request_id": _rid()})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"code": "INTERNAL", "message": "Erreur interne du service.",
                                                  "details": None, "request_id": _rid()})


# Catalogue partagé (packages/contracts/models.json) : mêmes identifiants que le client web et E4.
MINIMIZE_METRICS = contracts.MINIMIZE_METRICS
MODELS_CATALOG = contracts.MODELS
# Porte G-DL : les modèles de deep learning restent fermés tant qu'elle n'est pas validée.
def is_gate_dl_open() -> bool:
    """Checks whether the Deep Learning gate (GATE_DL_OPEN) is dynamically enabled."""
    return os.getenv("GATE_DL_OPEN", "false").lower() in ("1", "true", "yes")

GATE_DL_OPEN = is_gate_dl_open()

# -------------------------------------------------------------
# Health Checks
# -------------------------------------------------------------
@app.get("/health/live", tags=["Health"])
def health_live():
    return {"status": "ok", "service": "e2-training-service", "timestamp": datetime.datetime.now(datetime.UTC).isoformat()}

@app.get("/health/ready", tags=["Health"])
def health_ready():
    db_health = check_db_health()
    mlflow_health = check_mlflow_health()
    is_ready = db_health.get("status") == "connected"
    return JSONResponse(
        status_code=200 if is_ready else 503,
        content={
            "status": "ready" if is_ready else "degraded",
            "service": "e2-training-service",
            "database": db_health,
            "mlflow": mlflow_health.get("status", "ready"),
            "mlflow_detail": mlflow_health
        }
    )

# -------------------------------------------------------------
# Models Catalog & Hardware Resources
# -------------------------------------------------------------
def _is_untrainable(m: Dict[str, Any]) -> bool:
    """Listed in the catalog, but its training code or its package is missing here."""
    return m["id"] not in CUSTOM_IMPLEMENTED if m.get("custom") else not is_model_available(m["id"])


def _untrainable_message(m: Dict[str, Any]) -> str:
    if m.get("custom"):
        return (f"{m['label']} est déclaré sans code d'entraînement : l'identifiant « {m['id']} » ne correspond à aucun algorithme "
                f"pris en charge ({', '.join(CUSTOM_IMPLEMENTED)}).")
    return f"{m['label']} n'est pas encore disponible à l'entraînement."


@app.get("/models/catalog", response_model=list[ModelSpec], tags=["Catalog"])
def get_catalog(task: str | None = None, modality: str | None = None):
    res = []
    gate_open = is_gate_dl_open()
    for m in admin_catalog.all_models():
        if task and task not in m["task"]:
            continue
        if modality and m.get("modality") != modality:
            continue
        item = dict(m)
        disabled = _is_untrainable(item)
        if item.get("deep_learning") and not gate_open:
            disabled = True
        item["disabled"] = disabled
        res.append(ModelSpec(**item))
    return res

@app.get("/training/resources", response_model=TrainingResources, tags=["Training"])
def get_resources():
    cpu_count = os.cpu_count() or 4
    gpu_count = 0
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
    except (ImportError, RuntimeError, AttributeError) as exc:
        logger.debug("GPU detection skipped: %s", exc)
    return TrainingResources(
        cpu=cpu_count,
        gpu=gpu_count,
        max_minutes=120,
        concurrency=max(1, min(cpu_count, 4)),
        budget_caps={"trials": 100, "max_minutes": 60, "models": 10}
    )

@app.post("/training/validate", response_model=ValidationReport, tags=["Training"])
def validate_training(req: TrainingValidateRequest):
    """Couche « training » : modèle connu, compatible avec le type de pipeline, métrique adaptée, porte G-DL, budget, hyperparamètres."""
    issues: list[ValidationIssue] = []
    admin_catalog._sync()
    m = admin_catalog.model_by_id(req.model_id)
    if m is None:
        issues.append(ValidationIssue(code="T_MODEL", severity="error", path="model_id", message=f"Modèle inconnu : {req.model_id}."))
    else:
        if m.get("deep_learning") and not is_gate_dl_open():
            issues.append(ValidationIssue(code="T_GATE_DL", severity="error", path="model_id",
                                          message="Les modèles de deep learning sont fermés tant que la porte G-DL n'est pas validée."))
        elif _is_untrainable(m):
            issues.append(ValidationIssue(code="T_UNAVAILABLE", severity="error", path="model_id", message=_untrainable_message(m),
                                          hint="Choisissez un modèle disponible ; certains types de pipeline n'en ont pas encore."))
        if req.task and req.task not in m["task"]:
            issues.append(ValidationIssue(code="T_TASK", severity="error", path="model_id", message=f"{m['label']} ne gère pas le type « {req.task} »."))

        # Validation des hyperparamètres contre le JSON Schema du modèle
        props = m.get("params_schema", {}).get("properties", {})
        for param_name, param_val in req.params.items():
            if param_name not in props:
                if param_name != "cv_folds":
                    allowed_p = ", ".join(props.keys()) or "aucun"
                    issues.append(ValidationIssue(
                        code="T_PARAM",
                        severity="error",
                        path=f"params.{param_name}",
                        message=f"Paramètre inconnu pour {m.get('label', req.model_id)} : '{param_name}'.",
                        hint=f"Paramètres acceptés : {allowed_p}.",
                    ))
                continue
            spec = props[param_name]
            if spec.get("type") == "integer" and not isinstance(param_val, int):
                issues.append(ValidationIssue(code="T_PARAM", severity="error", path=f"params.{param_name}",
                                              message=f"Le paramètre '{param_name}' doit être un entier."))
            elif spec.get("type") == "number" and not isinstance(param_val, (int, float)):
                issues.append(ValidationIssue(code="T_PARAM", severity="error", path=f"params.{param_name}",
                                              message=f"Le paramètre '{param_name}' doit être un nombre."))
            if "minimum" in spec and isinstance(param_val, (int, float)) and param_val < spec["minimum"]:
                issues.append(ValidationIssue(code="T_PARAM", severity="error", path=f"params.{param_name}",
                                              message=f"Le paramètre '{param_name}' ({param_val}) est inférieur au minimum ({spec['minimum']})."))
            if "maximum" in spec and isinstance(param_val, (int, float)) and param_val > spec["maximum"]:
                issues.append(ValidationIssue(code="T_PARAM", severity="error", path=f"params.{param_name}",
                                              message=f"Le paramètre '{param_name}' ({param_val}) dépasse le maximum ({spec['maximum']})."))

    if req.task and req.primary_metric not in contracts.pipeline_type(req.task)["metrics"]:
        allowed = ", ".join(contracts.pipeline_type(req.task)["metrics"])
        issues.append(ValidationIssue(code="T_METRIC", severity="error", path="primary_metric",
                                      message=f"La métrique « {req.primary_metric} » ne convient pas au type {req.task}.", hint=f"Choisissez parmi : {allowed}."))
    elif req.primary_metric in admin_catalog.custom_metrics() and req.primary_metric not in EXTRA_METRICS.get(req.task or "classification", ()):
        issues.append(ValidationIssue(code="T_METRIC", severity="error", path="primary_metric",
                                      message=f"La métrique déclarée « {req.primary_metric} » n'a pas de calcul : les modèles seraient comparés sans valeur.",
                                      hint=f"Identifiants calculés : {', '.join(EXTRA_METRICS.get(req.task or 'classification', ())) or 'aucun pour ce type'}."))
    caps = {"trials": 100, "max_minutes": 60}
    for k, cap in caps.items():
        if req.budget and req.budget.get(k, 0) > cap:
            issues.append(ValidationIssue(code="T_BUDGET", severity="error", path=f"budget.{k}", message=f"{k} > plafond ({cap})."))
    status_ = "error" if any(i.severity == "error" for i in issues) else "ok"
    content_raw = json.dumps({"model_id": req.model_id, "params": req.params, "primary_metric": req.primary_metric, "budget": req.budget, "task": req.task}, sort_keys=True)
    c_hash = f"sha256:{hashlib.sha256(content_raw.encode('utf-8')).hexdigest()[:16]}"
    return ValidationReport(
        subject={"kind": "TrainingConfig", "id": req.model_id},
        content_hash=c_hash,
        status=status_,
        layers=[ValidationLayer(layer="training", status=status_, issues=issues)]
    )

def _utc_iso(value: Any) -> Any:
    """Timestamps are stored in UTC, but older TIMESTAMP columns drop the offset: put it back so browsers convert them."""
    if not value:
        return value
    ts = value if isinstance(value, datetime.datetime) else datetime.datetime.fromisoformat(value)
    return (ts if ts.tzinfo else ts.replace(tzinfo=datetime.UTC)).isoformat()


def _to_training_job(j: TrainingJobModel) -> TrainingJob:
    return TrainingJob(
        id=j.id,
        status=j.status,
        progress=j.progress,
        metrics=j.metrics,
        logs_ref=j.logs_ref,
        run_id=j.run_id,
        error_code=j.error_code,
        message=j.message,
        model_id=j.model_id,
        # databases created by an older E2 still have a timestamp column here (repair_schema only adds columns)
        created_at=_utc_iso(j.created_at),
    )


def _to_experiment_run(r: ExperimentRunModel) -> ExperimentRun:
    return ExperimentRun(
        id=r.id,
        project_id=r.project_id,
        name=r.name,
        model_id=r.model_id,
        config_hash=r.config_hash,
        protocol_hash=r.protocol_hash,
        split_id=r.split_id,
        preprocess_spec_id=r.preprocess_spec_id,
        primary_metric=r.primary_metric,
        params=r.params,
        metrics=r.metrics,
        metrics_std=r.metrics_std,
        test_metrics=r.test_metrics,
        test_evaluated=r.test_evaluated,
        artifacts=r.artifacts or [],
        curve=r.curve,
        confusion_matrix=r.confusion_matrix,
        mlflow_run_id=r.mlflow_run_id or "",
        execution_id=r.execution_id,
        workflow_version_id=r.workflow_version_id,
        duration_s=r.duration_s,
        seed=r.seed,
        created_at=_utc_iso(r.created_at),
    )


def _to_model_version(m: ModelRegistryModel) -> ModelVersion:
    return ModelVersion(
        id=m.id,
        name=m.name,
        version=m.version,
        run_id=m.run_id,
        alias=m.alias,
        artifact_ref=m.artifact_ref,
        created_at=_utc_iso(m.created_at),
        input_schema=m.input_schema,
        environment=m.environment,
        checksum=m.checksum,
        test_evaluated=m.test_evaluated,
        workflow_version_id=m.workflow_version_id,
        decision_threshold=m.decision_threshold,
    )


# -------------------------------------------------------------
# Jobs & Tuning Studies
# -------------------------------------------------------------
DB_DEP = Depends(get_db)
IDEM_HEADER = Header(None, alias="Idempotency-Key")


def _idempotent(db: Session, key: str | None, kind: str, current: Any, run: Any) -> Any:
    """Replays the stored response when E4 retries a POST with the same Idempotency-Key, instead of training twice.
    shortcut: two concurrent first calls with one key can both run; fine while E4 sends each key once per attempt."""
    if not key:
        return run()
    row = db.get(IdempotencyKeyModel, key)
    if row is not None:
        if row.kind != kind:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED", f"Clé d'idempotence déjà utilisée pour une autre opération ({row.kind}).")
        return current(row.response["id"])  # the job's state now (it keeps running after the first POST)
    out = run()
    db.add(IdempotencyKeyModel(key=key, kind=kind, response=out.model_dump(mode="json")))
    db.commit()
    return out



def _extract_execution_id(req: Any) -> str | None:
    ref = getattr(req, "execution_ref", None) or {}
    return getattr(req, "execution_id", None) or (ref.get("execution_id") if isinstance(ref, dict) else None)


def _extract_workflow_version_id(req: Any) -> str | None:
    ref = getattr(req, "execution_ref", None) or {}
    return getattr(req, "workflow_version_id", None) or (ref.get("workflow_version_id") if isinstance(ref, dict) else None)


def _require_orchestrator(authorization: str | None, req: Any = None) -> None:
    """Enforce rule D2: when E4_SERVICE_TOKEN is configured, training/tuning jobs must come from E4."""
    expected = os.getenv("E4_SERVICE_TOKEN", "")
    if not expected:
        return
    if not hmac.compare_digest(authorization or "", f"Bearer {expected}"):
        raise api_error(403, "FORBIDDEN_INTERNAL", "L'entraînement ne peut être lancé que par l'orchestrateur E4 (règle D2).")
    if req is not None and not _extract_execution_id(req):
        raise api_error(403, "FORBIDDEN_INTERNAL", "execution_ref.execution_id requis pour lancer un entraînement (règle D2).")


@app.post("/training/jobs", response_model=TrainingJob, tags=["Training"])
def create_training_job(req: TrainModelRequest, background: BackgroundTasks, db: Session = DB_DEP,
                        idempotency_key: str | None = IDEM_HEADER,
                        authorization: str | None = Header(default=None)):
    """Returns the job at once (status queued); training runs in the background, poll GET /training/jobs/{id}."""
    _require_orchestrator(authorization, req)
    return _idempotent(db, idempotency_key, "training_job", lambda i: get_training_job(i, db),
                       lambda: _queue_training_job(req, db, background))


def _check_model(model_id: str) -> Dict[str, Any]:
    m = admin_catalog.model_by_id(model_id)
    if m is None:
        raise api_error(404, "NOT_FOUND", f"Modèle inconnu : {model_id}")
    if m.get("deep_learning") and not is_gate_dl_open():
        raise api_error(400, "GATE_DL_CLOSED", f"Le modèle '{model_id}' requiert l'activation de la porte Deep Learning (GATE_DL_OPEN=true).")
    if _is_untrainable(m):
        raise api_error(400, "MODEL_UNAVAILABLE", _untrainable_message(m))
    return m


def _new_job(req: Any, job_id: str, study_id: str | None = None) -> TrainingJobModel:
    return TrainingJobModel(id=job_id, project_id=req.project_id, model_id=req.model_id, status="queued", progress=0.0,
                            study_id=study_id, created_at=datetime.datetime.now(datetime.UTC).isoformat())


def _queue_training_job(req: TrainModelRequest, db: Session, background: BackgroundTasks) -> TrainingJob:
    _check_model(req.model_id)
    job = _new_job(req, f"job_{uuid.uuid4().hex[:8]}")
    db.add(job)
    db.commit()
    background.add_task(_run_job, job.id, req, _train_job_body, "TRAINING_FAILED")
    return _to_training_job(job)


def _run_job(job_id: str, req: Any, work: Any, error_code: str) -> None:
    """Background body with its own session. A crash marks the job (and its study) failed, never left running.
    shortcut: jobs run in this process's thread pool and are lost on restart (marked failed at startup);
    move to a real queue (Celery/RQ) if jobs must survive restarts or scale out."""
    with SessionLocal() as db:
        job = db.get(TrainingJobModel, job_id)
        if job is None or job.status != "queued":   # cancelled before it started
            return
        study = db.get(TuningStudyModel, job.study_id) if job.study_id else None
        job.status, job.progress = "running", 0.1
        if study is not None:
            study.status = "running"
        db.commit()
        try:
            work(req, db, job, study)
        except Exception as e:
            logger.exception("Background job %s failed", job_id)
            db.rollback()
            job.status, job.error_code, job.message = "failed", error_code, str(e)
            if study is not None:
                study.status = "failed"
            db.commit()


def _cancelled(db: Session, job: TrainingJobModel) -> bool:
    """Cancel only takes effect between steps: a running fit/Optuna study is not interrupted, its result is dropped."""
    db.refresh(job)
    return job.status == "cancelled"


def _fail_interrupted_jobs() -> None:
    """Jobs still queued/running at startup were lost with the previous process."""
    with SessionLocal() as db:
        for job in db.query(TrainingJobModel).filter(TrainingJobModel.status.in_(ACTIVE)).all():
            job.status, job.error_code, job.message = "failed", "INTERRUPTED", "Le service a redémarré pendant le job."
            if job.study_id and (study := db.get(TuningStudyModel, job.study_id)) is not None:
                study.status = "failed"
        db.commit()


def _train_job_body(req: TrainModelRequest, db: Session, job: TrainingJobModel, study: Any) -> None:
    m = admin_catalog.model_by_id(req.model_id) or contracts.MODEL_BY_ID[req.model_id]
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    now_str = job.created_at
    task = req.task or "classification"
    split = _fetch_split(req.split_id)
    X_train, y_train, X_val, y_val = load_train_val(req.split_id, task, req.seed, req.target, req.preprocess_spec_id)
    preprocessor = build_split_preprocessor(split, req.preprocess_spec_id, req.target)
    raw_input_schema, class_labels = get_split_metadata(split, req.target)
    cv_folds = int(((split or {}).get("split_spec") or {}).get("cv_folds") or req.params.get("cv_folds") or 1)

    result = train_model(
        model_id=req.model_id,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task=task,
        params=req.params,
        seed=req.seed,
        run_id=run_id,
        cv_folds=cv_folds,
        preprocessor=preprocessor,
        allow_custom=bool(m.get("custom")),
        extra_metrics=admin_catalog.custom_metrics(),
        input_schema=raw_input_schema,
        class_labels=class_labels,
    )

    config_hash = calculate_config_hash(req.model_id, req.params, req.seed)
    protocol_hash = calculate_protocol_hash(req.split_id, req.preprocess_spec_id, req.primary_metric, req.target or "")

    mlflow_run_id = log_training_run(
        project_id=req.project_id,
        run_id=run_id,
        model_id=req.model_id,
        params=req.params,
        metrics=result["metrics"],
        tags={"protocol_hash": protocol_hash, "split_id": req.split_id},
        artifact_path=result.get("artifact_path")
    )

    run = ExperimentRunModel(
        id=run_id,
        project_id=req.project_id,
        name=f"{m.get('label', req.model_id)} Run",
        model_id=req.model_id,
        config_hash=config_hash,
        protocol_hash=protocol_hash,
        split_id=req.split_id,
        preprocess_spec_id=req.preprocess_spec_id,
        primary_metric=req.primary_metric,
        params=req.params,
        metrics=result["metrics"],
        metrics_std=result.get("metrics_std"),
        test_evaluated=False,
        artifacts=[{"name": result["artifact_filename"], "kind": "joblib", "checksum": result["checksum"]}],
        confusion_matrix=result["diagnostics"].get("confusion_matrix"),
        mlflow_run_id=mlflow_run_id,
        execution_id=_extract_execution_id(req),
        workflow_version_id=_extract_workflow_version_id(req),
        duration_s=result["duration_s"],
        seed=req.seed,
        created_at=now_str
    )
    if _cancelled(db, job):
        return
    db.add(run)
    job.status = "succeeded"
    job.progress = 1.0
    job.metrics = result["metrics"]
    job.run_id = run_id
    job.completed_at = datetime.datetime.now(datetime.UTC).replace(tzinfo=None)
    db.commit()


@app.get("/training/jobs", response_model=list[TrainingJob], tags=["Training"])
def list_training_jobs(project_id: str | None = None, db: Session = DB_DEP):
    q = db.query(TrainingJobModel)
    if project_id:
        q = q.filter(TrainingJobModel.project_id == project_id)
    return [_to_training_job(j) for j in q.all()]

@app.get("/training/jobs/{id}", response_model=TrainingJob, tags=["Training"])
def get_training_job(id: str, db: Session = DB_DEP):
    j = db.query(TrainingJobModel).filter(TrainingJobModel.id == id).first()
    if not j:
        raise api_error(404, "NOT_FOUND", f"Job introuvable : {id}")
    return _to_training_job(j)


ACTIVE = ("queued", "running")


def _cancel_job(db: Session, j: TrainingJobModel) -> None:
    """Idempotent: a finished job is returned unchanged. A running job's result is dropped by the worker (_cancelled)."""
    if j.status in ACTIVE:
        j.status, j.error_code, j.message = "cancelled", "CANCELLED", "Annulé à la demande de l'orchestrateur."
        db.commit()


@app.post("/training/jobs/{id}/cancel", response_model=TrainingJob, tags=["Training"])
def cancel_training_job(id: str, db: Session = DB_DEP):
    j = db.query(TrainingJobModel).filter(TrainingJobModel.id == id).first()
    if not j:
        raise api_error(404, "NOT_FOUND", f"Job introuvable : {id}")
    _cancel_job(db, j)
    return _to_training_job(j)

@app.delete("/training/jobs/{id}", status_code=204, tags=["Training"])
def delete_training_job(id: str, db: Session = DB_DEP):
    """Deletes a finished job. The run it produced is kept (delete it from the runs list)."""
    j = db.query(TrainingJobModel).filter(TrainingJobModel.id == id).first()
    if j is None:
        return Response(status_code=204)
    if j.status in ACTIVE:
        raise api_error(409, "JOB_ACTIVE", "Ce job est en cours : annulez-le avant de le supprimer.")
    for st in db.query(TuningStudyModel).filter(TuningStudyModel.job_id == id).all():
        db.query(StudyTrialModel).filter(StudyTrialModel.study_id == st.id).delete(synchronize_session=False)
        db.delete(st)
    db.delete(j)
    db.commit()
    return Response(status_code=204)


@app.post("/tuning/studies", response_model=Study, tags=["Tuning"])
def create_tuning_study(req: TuneModelRequest, background: BackgroundTasks, db: Session = DB_DEP,
                        idempotency_key: str | None = IDEM_HEADER,
                        authorization: str | None = Header(default=None)):
    """Returns the study at once (status queued); Optuna runs in the background, poll GET /tuning/studies/{id}."""
    _require_orchestrator(authorization, req)
    return _idempotent(db, idempotency_key, "tuning_study", lambda i: get_study(i, db),
                       lambda: _queue_tuning_study(req, db, background))


def _queue_tuning_study(req: TuneModelRequest, db: Session, background: BackgroundTasks) -> Study:
    _check_model(req.model_id)
    study_id = f"study_{uuid.uuid4().hex[:8]}"
    job = _new_job(req, f"job_tune_{uuid.uuid4().hex[:8]}", study_id)
    db.add(job)
    db.add(TuningStudyModel(id=study_id, job_id=job.id, status="queued"))
    db.commit()
    background.add_task(_run_job, job.id, req, _tune_job_body, "TUNING_FAILED")
    return get_study(study_id, db)


def _tune_job_body(req: TuneModelRequest, db: Session, job: TrainingJobModel, study: TuningStudyModel) -> None:
    m = admin_catalog.model_by_id(req.model_id) or contracts.MODEL_BY_ID[req.model_id]
    study_id = study.id
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    now_str = job.created_at
    task = req.task or "classification"
    split = _fetch_split(req.split_id)
    X_train, y_train, X_val, y_val = load_train_val(req.split_id, task, req.seed, req.target, req.preprocess_spec_id)
    preprocessor = build_split_preprocessor(split, req.preprocess_spec_id, req.target)
    raw_input_schema, class_labels = get_split_metadata(split, req.target)
    cv_folds = int(((split or {}).get("split_spec") or {}).get("cv_folds") or 1)
    if preprocessor is not None:
        from sklearn.base import clone
        _hpo_prep = clone(preprocessor)
        X_train_hpo = _hpo_prep.fit_transform(X_train)
        X_val_hpo = _hpo_prep.transform(X_val)
    else:
        X_train_hpo, X_val_hpo = X_train, X_val

    # Run Optuna study
    hpo_res = run_optuna_study(
        model_id=req.model_id,
        params_schema=m.get("params_schema", {}),
        X_train=X_train_hpo,
        y_train=y_train,
        X_val=X_val_hpo,
        y_val=y_val,
        task=task,
        primary_metric=req.primary_metric,
        n_trials=req.n_trials,
        timeout_seconds=req.max_minutes * 60,
        seed=req.seed
    )

    # Save all trials into database
    trials_models = []
    for t in hpo_res["trials"]:
        t_model = StudyTrialModel(
            id=f"trial_{study_id}_{t['n']}",
            study_id=study_id,
            n=t["n"],
            value=t["value"],
            params=t["params"],
            state=t["state"]
        )
        trials_models.append(t_model)
    db.add_all(trials_models)

    # Train final winning model with best parameters
    best_params = hpo_res["best_params"]
    final_model_res = train_model(
        model_id=req.model_id,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task=task,
        params=best_params,
        seed=req.seed,
        run_id=run_id,
        cv_folds=cv_folds,
        preprocessor=preprocessor,
        allow_custom=bool(m.get("custom")),
        extra_metrics=admin_catalog.custom_metrics(),
        input_schema=raw_input_schema,
        class_labels=class_labels,
    )

    config_hash = calculate_config_hash(req.model_id, best_params, req.seed)
    protocol_hash = calculate_protocol_hash(req.split_id, req.preprocess_spec_id, req.primary_metric, req.target or "")

    mlflow_run_id = log_training_run(
        project_id=req.project_id,
        run_id=run_id,
        model_id=req.model_id,
        params=best_params,
        metrics=final_model_res["metrics"],
        tags={"protocol_hash": protocol_hash, "study_id": study_id, "optuna_tuned": "true"},
        artifact_path=final_model_res.get("artifact_path")
    )

    run = ExperimentRunModel(
        id=run_id,
        project_id=req.project_id,
        name=f"{m.get('label', req.model_id)} Optuna Best",
        model_id=req.model_id,
        config_hash=config_hash,
        protocol_hash=protocol_hash,
        split_id=req.split_id,
        preprocess_spec_id=req.preprocess_spec_id,
        primary_metric=req.primary_metric,
        params=best_params,
        metrics=final_model_res["metrics"],
        test_evaluated=False,
        artifacts=[{"name": final_model_res["artifact_filename"], "kind": "joblib", "checksum": final_model_res["checksum"]}],
        confusion_matrix=final_model_res["diagnostics"].get("confusion_matrix"),
        mlflow_run_id=mlflow_run_id,
        execution_id=_extract_execution_id(req),
        workflow_version_id=_extract_workflow_version_id(req),
        duration_s=final_model_res["duration_s"],
        seed=req.seed,
        created_at=now_str
    )
    if _cancelled(db, job):
        db.rollback()   # drop the pending trials too
        return
    db.add(run)
    study.status = "succeeded"
    study.run_id = run_id
    job.status = "succeeded"
    job.progress = 1.0
    job.metrics = final_model_res["metrics"]
    job.run_id = run_id
    job.completed_at = datetime.datetime.now(datetime.UTC).replace(tzinfo=None)
    db.commit()


@app.post("/tuning/studies/{id}/cancel", response_model=Study, tags=["Tuning"])
def cancel_study(id: str, db: Session = DB_DEP):
    s = db.query(TuningStudyModel).filter(TuningStudyModel.id == id).first()
    if not s:
        raise api_error(404, "NOT_FOUND", f"Étude introuvable : {id}")
    if s.status in ACTIVE:
        s.status = "cancelled"
    job = db.query(TrainingJobModel).filter(TrainingJobModel.id == s.job_id).first()
    if job is not None:
        _cancel_job(db, job)
    db.commit()
    return get_study(id, db)


@app.get("/tuning/studies/{id}", response_model=Study, tags=["Tuning"])
def get_study(id: str, db: Session = DB_DEP):
    s = db.query(TuningStudyModel).filter(TuningStudyModel.id == id).first()
    if not s:
        raise api_error(404, "NOT_FOUND", f"Étude introuvable : {id}")
    job = db.query(TrainingJobModel).filter(TrainingJobModel.id == s.job_id).first()
    if job is None:
        raise api_error(409, "JOB_MISSING", f"Le job {s.job_id} de cette étude est introuvable.")
    trials_db = db.query(StudyTrialModel).filter(StudyTrialModel.study_id == id).order_by(StudyTrialModel.n.asc()).all()
    trials = [StudyTrial(n=t.n, value=t.value) for t in trials_db]
    return Study(
        id=s.id,
        job_id=s.job_id,
        status=s.status,
        run_id=s.run_id,
        trials=trials,
        best_trial=max(trials, key=lambda t: t.value) if trials else None,
        job=_to_training_job(job),
    )

# -------------------------------------------------------------
# Experiments & Leaderboards
# -------------------------------------------------------------
@app.get("/experiments", response_model=list[ExperimentRun], tags=["Experiments"])
def list_experiments(
    project_id: str | None = None,
    model_id: str | None = None,
    execution_id: str | None = None,
    split_id: str | None = None,
    db: Session = DB_DEP
):
    q = db.query(ExperimentRunModel)
    if split_id:
        q = q.filter(ExperimentRunModel.split_id == split_id)
    if project_id:
        q = q.filter(ExperimentRunModel.project_id == project_id)
    if model_id:
        q = q.filter(ExperimentRunModel.model_id == model_id)
    if execution_id:
        q = q.filter(ExperimentRunModel.execution_id == execution_id)
    return [_to_experiment_run(r) for r in q.all()]

@app.get("/experiments/{id}", response_model=ExperimentRun, tags=["Experiments"])
def get_experiment_run(id: str, db: Session = DB_DEP):
    r = db.query(ExperimentRunModel).filter(ExperimentRunModel.id == id).first()
    if not r:
        raise api_error(404, "NOT_FOUND", f"Run introuvable : {id}")
    return _to_experiment_run(r)

def _run_task(r: ExperimentRunModel) -> str:
    """Infer the run's task from its model's supported tasks and primary_metric."""
    model_tasks = (admin_catalog.model_by_id(r.model_id) or {}).get("task") or []
    candidates = model_tasks if model_tasks else list(contracts.PIPELINE_TYPES.keys())
    return next(
        (t for t in candidates if r.primary_metric in (contracts.PIPELINE_TYPES.get(t) or {}).get("metrics", [])),
        candidates[0] if candidates else "classification",
    )


def final_evaluate(db: Session, r: ExperimentRunModel) -> Dict[str, float]:
    """L3, single use: scores the run's saved model on the sealed test rows and stores test_metrics.
    Raises ValueError when already evaluated, FileNotFoundError when the model artifact is gone."""
    if r.test_evaluated:
        raise ValueError(f"Le test final du run {r.id} a déjà été exécuté (usage unique).")
    name = (r.artifacts or [{}])[0].get("name")
    path = _find_artifact_file(name, r.id) if name else None
    if path is None:
        raise FileNotFoundError(f"Artefact du modèle introuvable pour le run {r.id} : {name}")
    r.test_metrics = {k: float(v) for k, v in evaluate_on_test(_load_artifact(path), _run_task(r), r.seed, r.split_id, extra_metrics=admin_catalog.custom_metrics()).items()
                      if isinstance(v, (int, float))}
    r.test_evaluated = True
    db.query(ModelRegistryModel).filter(ModelRegistryModel.run_id == r.id).update(
        {ModelRegistryModel.test_evaluated: True}, synchronize_session=False
    )
    db.commit()
    db.refresh(r)
    return r.test_metrics


@app.patch("/experiments/{id}", response_model=ExperimentRun, tags=["Experiments"])
def update_experiment_run(id: str, req: RunUpdateRequest, db: Session = DB_DEP):
    r = db.query(ExperimentRunModel).filter(ExperimentRunModel.id == id).first()
    if not r:
        raise api_error(404, "NOT_FOUND", f"Run introuvable : {id}")
    name = req.name.strip()
    if not name:
        raise api_error(400, "BAD_REQUEST", "Le nom ne peut pas être vide.")
    r.name = name
    db.commit()
    return _to_experiment_run(r)


@app.delete("/experiments/{id}", status_code=204, tags=["Experiments"])
def delete_experiment_run(id: str, db: Session = DB_DEP):
    """Blocked while a registered model version still points at the run."""
    r = db.query(ExperimentRunModel).filter(ExperimentRunModel.id == id).first()
    if r is None:
        return Response(status_code=204)
    used = [f"{m.name} v{m.version}" for m in db.query(ModelRegistryModel).filter(ModelRegistryModel.run_id == id)]
    if used:
        raise api_error(409, "IN_USE", f"Run utilisé par le registre ({', '.join(used)}) : supprimez d'abord ces versions.", {"model_versions": used})
    for a in r.artifacts or []:
        path = _find_artifact_file(a.get("name"), r.id) if a.get("name") else None
        try:
            if path:
                Path(path).unlink(missing_ok=True)
        except OSError:
            logger.warning("artefact non supprimé : %s", path)
    db.query(TrainingJobModel).filter(TrainingJobModel.run_id == id).update({TrainingJobModel.run_id: None}, synchronize_session=False)
    db.delete(r)
    db.commit()
    return Response(status_code=204)


@app.post("/experiments/{id}/final-evaluation", response_model=ExperimentRun, tags=["Experiments"])
def evaluate_final_test(id: str, db: Session = DB_DEP):
    """L3 sensitive evaluation on the sealed test partition for run id."""
    r = db.query(ExperimentRunModel).filter(ExperimentRunModel.id == id).first()
    if not r:
        raise api_error(404, "NOT_FOUND", f"Run introuvable : {id}")
    try:
        final_evaluate(db, r)
    except ValueError as e:
        raise api_error(409, "ALREADY_EVALUATED", str(e))
    except FileNotFoundError as e:
        raise api_error(409, "ARTIFACT_MISSING", str(e))
    return _to_experiment_run(r)

@app.post("/experiments/compare", response_model=Leaderboard, tags=["Experiments"])
def compare_experiments(req: CompareRequest, db: Session = DB_DEP):
    if not req.run_ids:
        raise api_error(400, "VALIDATION", "Au moins un run est requis.")

    # Query database for matching runs
    runs = db.query(ExperimentRunModel).filter(ExperimentRunModel.id.in_(req.run_ids)).all()
    found_ids = {r.id for r in runs}
    missing = [rid for rid in req.run_ids if rid not in found_ids]
    if missing:
        raise api_error(404, "NOT_FOUND", f"Run introuvable : {missing[0]}")

    # Check protocol hash consistency
    protocol_hashes = {r.protocol_hash for r in runs}
    if len(protocol_hashes) > 1:
        raise api_error(422, "PROTOCOL_MISMATCH",
                        "Les runs ne partagent pas le même protocole (split, métrique principale, validation).",
                        {"protocols": [{"run_id": r.id, "protocol_hash": r.protocol_hash,
                                        "primary_metric": r.primary_metric} for r in runs]})

    # Preserve request order for initial sort, then sort by metric
    run_dict = {r.id: r for r in runs}
    ordered_runs = [run_dict[rid] for rid in req.run_ids]
    metric = ordered_runs[0].primary_metric
    direction = "minimize" if metric in MINIMIZE_METRICS else "maximize"
    worst = float("inf") if direction == "minimize" else float("-inf")
    sorted_runs = sorted(ordered_runs, key=lambda r: (r.metrics or {}).get(metric, worst), reverse=direction == "maximize")
    entries = [LeaderboardEntry(run_id=r.id, rank=i, metrics=r.metrics) for i, r in enumerate(sorted_runs, 1)]
    return Leaderboard(protocol_hash=ordered_runs[0].protocol_hash, primary_metric=metric, direction=direction, entries=entries)

# -------------------------------------------------------------
# Model Registry & Inference
# -------------------------------------------------------------
@app.get("/models/registry", response_model=list[ModelVersion], tags=["Registry"])
def list_registry(project_id: str | None = None, db: Session = DB_DEP):
    q = db.query(ModelRegistryModel)
    if project_id:
        q = q.filter(ModelRegistryModel.project_id == project_id)
    return [_to_model_version(m) for m in q.all()]

@app.post("/models/register", response_model=ModelVersion, tags=["Registry"])
@app.post("/models/registry", response_model=ModelVersion, tags=["Registry"])
def register_model(req: ModelRegisterRequest, db: Session = DB_DEP, idempotency_key: str | None = IDEM_HEADER):
    """Registers a validated experiment run into the Model Registry with an assigned version."""
    def run() -> ModelVersion:
        try:
            return _to_model_version(register_model_version(db, req))
        except (ValueError, FileNotFoundError) as e:
            raise api_error(404, "NOT_FOUND", str(e))
    return _idempotent(db, idempotency_key, "model_version", ModelVersion, run)

@app.put("/models/registry/{id}/alias", response_model=ModelVersion, tags=["Registry"])  # E4 promotion
@app.patch("/models/registry/{id}/alias", response_model=ModelVersion, tags=["Registry"])
def update_alias(id: str, req: ModelAliasUpdateRequest, db: Session = DB_DEP):
    """Updates the deployment alias (candidate, staging, production) of a registered model version."""
    try:
        model_ver = update_model_alias(db, id, req.alias)
        return _to_model_version(model_ver)
    except (ValueError, FileNotFoundError) as e:
        raise api_error(404, "NOT_FOUND", str(e))

@app.put("/models/registry/{id}/threshold", response_model=ModelVersion, tags=["Registry"])
def update_threshold(id: str, req: ModelThresholdUpdateRequest, db: Session = DB_DEP):
    """Sets the decision threshold of a binary classifier; predictions use it at once, the model is not retrained."""
    try:
        estimator, m = get_model_from_registry(db, id)
    except (ValueError, FileNotFoundError) as e:
        raise api_error(404, "NOT_FOUND", str(e))
    if m is None:
        raise api_error(404, "NOT_FOUND", f"Modèle introuvable dans le registre : {id}")
    if not is_binary_classifier(estimator):
        raise api_error(409, "THRESHOLD_NOT_APPLICABLE", "Le seuil de décision ne s'applique qu'à une classification à deux classes.")
    m.decision_threshold = req.decision_threshold
    db.commit()
    return _to_model_version(m)

@app.get("/models/registry/{id}", response_model=ModelDetail, tags=["Registry"])
def get_registry_model(id: str, db: Session = DB_DEP):
    m = db.query(ModelRegistryModel).filter(ModelRegistryModel.id == id).first()
    if not m:
        raise api_error(404, "NOT_FOUND", f"Modèle introuvable dans le registre : {id}")
    run = db.query(ExperimentRunModel).filter(ExperimentRunModel.id == m.run_id).first()
    if run is None:
        raise api_error(409, "RUN_MISSING", f"Le run {m.run_id} de ce modèle est introuvable.")
    return ModelDetail(**_to_model_version(m).model_dump(), run=_to_experiment_run(run))

@app.delete("/models/registry/{id}", status_code=204, tags=["Registry"])
def delete_registry_model(id: str, db: Session = DB_DEP):
    """A production version must be demoted first."""
    m = db.query(ModelRegistryModel).filter(ModelRegistryModel.id == id).first()
    if m is None:
        return Response(status_code=204)
    if m.alias == "production":
        raise api_error(409, "IN_PRODUCTION", "Version en production : changez son alias avant de la supprimer.")
    db.delete(m)
    db.commit()
    return Response(status_code=204)


@app.post("/inference/predict", response_model=PredictResult, tags=["Inference"])
def predict(req: PredictRequest, db: Session = DB_DEP):
    """Executes real-time or batch inference using the loaded model from registry."""
    try:
        return run_inference(db, req)
    except (ValueError, FileNotFoundError) as e:
        msg = str(e)
        if "introuvable" in msg.lower():
            raise api_error(404, "NOT_FOUND", msg)
        raise api_error(422, "INFERENCE_ERROR", msg)


# -------------------------------------------------------------
# Internal DAG Nodes (E4 Orchestrator Handlers)
# -------------------------------------------------------------
@app.post("/internal/nodes/train-model", response_model=NodeExecutionResult, tags=["Internal Nodes"])
def node_train_model(req: NodeExecutionRequest, db: Session = DB_DEP):
    """Executes the 'train.model' DAG node for E4 Orchestrator."""
    return handle_train_model(db, req)


@app.post("/internal/nodes/train-tune", response_model=NodeExecutionResult, tags=["Internal Nodes"])
def node_train_tune(req: NodeExecutionRequest, db: Session = DB_DEP):
    """Executes the 'train.tune' DAG node for E4 Orchestrator."""
    return handle_train_tune(db, req)


@app.post("/internal/nodes/eval-compare", response_model=NodeExecutionResult, tags=["Internal Nodes"])
def node_eval_compare(req: NodeExecutionRequest, db: Session = DB_DEP):
    """Executes the 'eval.compare' DAG node for E4 Orchestrator."""
    return handle_eval_compare(db, req)


@app.post("/internal/nodes/eval-final-test", response_model=NodeExecutionResult, tags=["Internal Nodes"])
def node_eval_final_test(req: NodeExecutionRequest, db: Session = DB_DEP):
    """Executes the 'eval.final_test' DAG node for E4 Orchestrator."""
    return handle_eval_final_test(db, req)


@app.post("/internal/nodes/model-register", response_model=NodeExecutionResult, tags=["Internal Nodes"])
def node_model_register(req: NodeExecutionRequest, db: Session = DB_DEP):
    """Executes the 'model.register' DAG node for E4 Orchestrator."""
    return handle_model_register(db, req)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)



