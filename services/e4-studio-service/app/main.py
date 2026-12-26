import asyncio
import datetime
import hashlib
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Optional

import httpx
from fastapi import Body, FastAPI, Header, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import adapters, admin_catalog, auth, export_bundle, reproduce  # noqa: F401  (adapters: tests swap its HTTP clients)
from .database import check_db_health, init_db
from .executor import TERMINAL, AlreadyFinished, Executor, node_keys
from .policy import BUDGET_CAPS, layer_status, missing_requirements, parse_ts, policy_issues
from .store import (APPROVALS_DB, AUDIT_DB, EXECUTIONS_DB, EXPORTS_DB, IDEMPOTENCY_DB, PROMOTIONS_DB, VERSIONS_DB,
                    WORKFLOWS_DB)
from .validation import structure_issues
from .schemas import (
    NodeType, Template, Workflow, WorkflowRow, WorkflowVersion, WorkflowVersionMeta,
    WorkflowCreateRequest, WorkflowVersionCreateRequest, WorkflowDiff, NodeDiff, NodeDiffChange,
    ValidationReport, ValidationLayer, ValidationIssue,
    Approval, ApprovalCreateRequest, Execution, ExecutionCreateRequest,
    ExportCreateRequest, ExportManifest,
    PromotionRequest, PromotionRecord, compute_canonical_hash
)

logger = logging.getLogger(__name__)

E1_SERVICE_URL = os.getenv("E1_SERVICE_URL", "")
E2_SERVICE_URL = os.getenv("E2_SERVICE_URL")  # e.g. http://e2-training-service:8002
E3_SERVICE_URL = os.getenv("E3_SERVICE_URL")  # e.g. http://e3-assistant-service:8003
DEV_USER = auth.DEV_USER  # actor when no verifiable token is sent (see auth.py for the modes)
APPROVAL_TTL_HOURS = int(os.getenv("APPROVAL_TTL_HOURS", "24"))  # spec: 24 h by default


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    seed_demo()
    EXECUTOR.recover()
    yield


app = FastAPI(
    title="AI Studio - E4 Visual Workflow Studio & MLOps Service",
    description="Microservice responsible for DAG editing, validation, approvals, execution engine, SSE, exports, and promotions",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def authenticate(request: Request, call_next):
    """Binds the actor of the request (E1 access JWT). See auth.py for the three modes."""
    if request.method == "OPTIONS" or request.url.path.startswith(auth.PUBLIC_PREFIXES):
        return await call_next(request)
    token = auth.bearer_of(request.headers, request.query_params)
    claims = auth.verify_access(token) if (token and auth.SECRET) else None
    if auth.SECRET and (token and claims is None or auth.REQUIRE_AUTH and claims is None):
        return JSONResponse(status_code=401, content={"code": "UNAUTHORIZED", "message": "Jeton d'accès absent, invalide ou expiré.",
                                                      "details": None, "request_id": _rid()}, headers={"WWW-Authenticate": "Bearer"})
    reset = auth.set_user(claims["sub"] if claims else auth.DEV_USER)
    try:
        return await call_next(request)
    finally:
        auth.reset_user(reset)


# -------------------------------------------------------------
# Uniform ApiError responses: {code, message, details, request_id}
# -------------------------------------------------------------
_DEFAULT_CODES = {400: "BAD_REQUEST", 401: "UNAUTHORIZED", 403: "FORBIDDEN", 404: "NOT_FOUND",
                  405: "METHOD_NOT_ALLOWED", 409: "CONFLICT", 422: "VALIDATION_ERROR"}


def _rid() -> str:
    return f"req_{uuid.uuid4().hex[:8]}"


def api_error(status_code: int, code: str, message: str, details: Any = None) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message, "details": details})


def not_found(kind: str, id_: Optional[str]) -> HTTPException:
    return api_error(404, "NOT_FOUND", f"{kind} introuvable : {id_}")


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


def now_utc() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def iso(dt: datetime.datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


from .contracts import contracts

# Catalogue partagé (packages/contracts/catalog.json) : plus de copie locale qui diverge du client web.
CANONICAL_NODE_TYPES = contracts.NODE_TYPES
CATALOG = {n["type"]: n for n in CANONICAL_NODE_TYPES}

# Un gabarit par type de pipeline (+ identifiants historiques conservés pour la classification).
STARTER_TEMPLATES = [
    {"id": f"tpl_{p['id']}", "label": p["label"], "description": p["description"], "task": p["id"],
     "params": ["dataset_version_id"] + [r["role"] for r in p["roles"]]}
    for p in contracts.PIPELINE_TYPES.values()
] + [
    {"id": "full_pipeline", "label": "Pipeline complet", "task": None,
     "description": "Dataset → split → prétraitement → modèles → comparaison → test final → enregistrement (type au choix).", "params": ["dataset_version_id", "target", "task"]},
    {"id": "quick_train", "label": "Entraînement rapide", "task": None,
     "description": "Dataset → split → prétraitement recommandé → un modèle → comparaison (type au choix).", "params": ["dataset_version_id", "target", "task"]},
    {"id": "tpl_tabular_classif", "label": "Classification Tabulaire Standard", "task": "classification",
     "description": "Pipeline classique : Ingestion -> Nettoyage -> Split 80/20 -> modèles -> Évaluation finale.", "params": ["dataset_version_id", "target"]},
    {"id": "tpl_optuna_tuning", "label": "AutoML avec Optimisation Hyperparamétrique", "task": "classification",
     "description": "Exploration des hyperparamètres avec comparaison sur jeu de validation.", "params": ["dataset_version_id", "target", "n_trials"]},
]

# Baseline initial workflow
DEFAULT_SPEC = {
    "schema_version": "1.0.0",
    "catalog_version": contracts.CATALOG_VERSION,
    "nodes": [
        {"id": "node_ds", "type": "data.dataset", "type_version": "1.0", "params": {"dataset_version_id": "dsv_churn_v1"}, "ui": {"x": 100, "y": 150}},
        {"id": "node_split", "type": "data.split", "type_version": "1.0", "params": {"strategy": "stratified", "test_ratio": 0.2, "cv_folds": 5, "seed": 42, "target": "churn"}, "ui": {"x": 350, "y": 150}},
        {"id": "node_prep", "type": "data.preprocess", "type_version": "1.0", "params": {"steps": []}, "ui": {"x": 600, "y": 250}},
        {"id": "node_train", "type": "train.model", "type_version": "1.0", "params": {"model_id": "gradient_boosting", "params": {"n_estimators": 100}, "primary_metric": "accuracy", "seed": 42}, "ui": {"x": 850, "y": 150}}
    ],
    "edges": [
        {"id": "e1", "from": {"node": "node_ds", "port": "dataset"}, "to": {"node": "node_split", "port": "dataset"}},
        {"id": "e2", "from": {"node": "node_split", "port": "split"}, "to": {"node": "node_train", "port": "split"}},
        {"id": "e3", "from": {"node": "node_split", "port": "split"}, "to": {"node": "node_prep", "port": "split"}},
        {"id": "e4", "from": {"node": "node_prep", "port": "spec"}, "to": {"node": "node_train", "port": "spec"}}
    ],
    "metadata": {"task": "classification", "target": "churn", "objective": {"primary_metric": "accuracy", "direction": "maximize"}, "origin": "human"}
}
DEFAULT_HASH = compute_canonical_hash(DEFAULT_SPEC)
SSE_POLL_INTERVAL = 0.5
EXECUTOR = Executor(EXECUTIONS_DB, lambda: iso(now_utc()))


def seed_demo() -> None:
    """Demo workflow, approval and execution, written once into an empty database."""
    if len(WORKFLOWS_DB):
        return
    boot = now_utc()
    WORKFLOWS_DB["wf_churn_01"] = {"id": "wf_churn_01", "project_id": "p_churn", "name": "Pipeline Prédiction Churn",
                                   "created_at": "2026-11-05T10:15:00Z", "latest_version_id": "wfv_01"}
    VERSIONS_DB["wfv_01"] = {"id": "wfv_01", "workflow_id": "wf_churn_01", "parent_version_id": None, "content_hash": DEFAULT_HASH,
                             "author": {"type": "user", "id": DEV_USER}, "created_at": "2026-11-05T10:15:00Z",
                             "origin": "human", "readiness": "draft", "label": "Version Initiale", "spec": DEFAULT_SPEC}
    APPROVALS_DB["appr_01"] = {"id": "appr_01", "project_id": "p_churn", "user_id": DEV_USER, "workflow_version_id": "wfv_01",
                               "content_hash": DEFAULT_HASH, "scope": "version", "operation_classes": ["L2"], "node_ids": ["node_train"],
                               "budget": {"trials": 50, "max_minutes": 30, "models": 2}, "mode": "guided", "method": "explicit_click",
                               "expires_at": iso(boot + datetime.timedelta(days=7)), "status": "active", "created_at": iso(boot)}
    times = ["2026-11-05T10:25:00Z", "2026-11-05T10:25:01Z", "2026-11-05T10:25:03Z", "2026-11-05T10:25:04Z", "2026-11-05T10:25:31Z"]
    runs = [{"node_id": n["id"], "node_type": n["type"], "attempt": 1, "status": "succeeded", "cached": n["type"] != "train.model",
             "progress": 1.0, "result_refs": [], "started_at": times[i], "finished_at": times[i + 1]}
            for i, n in enumerate(DEFAULT_SPEC["nodes"])]
    events = [{"type": "node_status", "node_id": r["node_id"], "status": st, "cached": r["cached"], "ts": r[k]}
              for r in runs for st, k in (("running", "started_at"), ("succeeded", "finished_at"))]
    events.append({"type": "execution_status", "status": "succeeded", "ts": times[-1]})
    EXECUTIONS_DB["exec_01"] = {"id": "exec_01", "workflow_id": "wf_churn_01", "workflow_version_id": "wfv_01", "content_hash": DEFAULT_HASH,
                                "approval_ids": ["appr_01"], "status": "succeeded", "reuse_from": None, "node_runs": runs,
                                "events": [{"id": i + 1, "execution_id": "exec_01", **ev} for i, ev in enumerate(events)],
                                "created_at": times[0], "finished_at": times[-1], "requested_by": DEV_USER}


def idempotent(kind: str, key: Optional[str], body: Dict[str, Any], create: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    """Idempotency-Key: replaying a request returns the first response and never creates a duplicate."""
    if not key:
        return create()
    rid = hashlib.sha256(f"{kind}:{key}".encode()).hexdigest()[:48]
    body_hash = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    prev = IDEMPOTENCY_DB.get(rid)
    if prev:
        if prev["request_hash"] != body_hash:
            raise api_error(409, "IDEMPOTENCY_CONFLICT", "Cette Idempotency-Key a déjà servi pour une requête différente.")
        return prev["response"]
    response = create()
    IDEMPOTENCY_DB[rid] = {"kind": kind, "request_hash": body_hash, "response": response, "created_at": iso(now_utc())}
    return response


# -------------------------------------------------------------
# Cross-service lookups (best effort, with local fallbacks)
# -------------------------------------------------------------
def project_mode(project_id: str) -> str:
    """Governance mode is owned by E3. Defaults to 'guided' when E3 is not configured or unreachable."""
    if not E3_SERVICE_URL:
        return "guided"
    try:
        r = httpx.get(f"{E3_SERVICE_URL}/assistant/mode", params={"project_id": project_id}, timeout=2.0)
        if r.status_code == 200:
            return r.json().get("mode", "guided")
    except httpx.HTTPError as e:
        logger.warning(f"E3 mode lookup failed for {project_id}: {e}")
    return "guided"


def budget_caps() -> Dict[str, int]:
    """Budget caps from E2 GET /training/resources; local BUDGET_CAPS when E2 is not configured or unreachable."""
    try:
        return {**BUDGET_CAPS, **adapters.budget_caps()}
    except adapters.AdapterError as e:
        if e.code != "UPSTREAM_NOT_CONFIGURED":
            logger.warning(f"E2 budget caps lookup failed, using local caps: {e.code} {e.message}")
        return dict(BUDGET_CAPS)


def upstream_issues(layer: str, owner: str, path: str, requests: List[tuple]) -> List[Dict[str, Any]]:
    """Runs (node_id, body) requests against an upstream validation route and keeps that layer's issues.
    Not configured → no issues (solo mode); unreachable or refused → one warning, the node itself will fail at run time."""
    issues: List[Dict[str, Any]] = []
    for node_id, body in requests:
        try:
            rep = adapters.validation_report(owner, path, body)
        except adapters.AdapterError as e:
            if e.code == "UPSTREAM_NOT_CONFIGURED":
                return []
            issues.append({"code": f"{layer.upper()}_LAYER_UNAVAILABLE", "severity": "warning", "node_id": node_id,
                           "message": f"Validation {layer} indisponible ({owner}) : {e.message}"})
            continue
        for lay in rep.get("layers") or []:
            if lay.get("layer") == layer:
                issues += [{**i, "node_id": i.get("node_id") or node_id} for i in lay.get("issues") or []]
    return issues


def data_issues(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Data layer = E1 POST /preprocessing/validate for each data.preprocess node (or the dataset alone)."""
    nodes = spec.get("nodes") or []
    ds = next((n for n in nodes if n["type"] == "data.dataset"), None)
    dsv = ((ds or {}).get("params") or {}).get("dataset_version_id")
    if not dsv:
        return []  # structure layer already reports the missing dataset
    target = (spec.get("metadata") or {}).get("target")
    pre = [n for n in nodes if n["type"] == "data.preprocess"] or [{"id": ds["id"], "params": {"steps": []}}]
    reqs = [(n["id"], {"dataset_version_id": dsv, "spec": {"steps": (n.get("params") or {}).get("steps") or []}, "target": target})
            for n in pre]
    return upstream_issues("data", "E1", "/preprocessing/validate", reqs)


def training_issues(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Training layer = E2 POST /training/validate for each train.model / train.tune node."""
    task = (spec.get("metadata") or {}).get("task")
    src = {(e["to"]["node"], e["to"]["port"]): e["from"]["node"] for e in spec.get("edges") or []}
    reqs = []
    for n in spec.get("nodes") or []:
        p = n.get("params") or {}
        if n["type"] not in ("train.model", "train.tune") or not p.get("model_id") or not p.get("primary_metric"):
            continue  # missing params are structure errors
        # Split and spec ids only exist after execution; E2 requires the fields, so send the upstream node as a pending ref.
        body = {"split_id": f"pending:{src.get((n['id'], 'split'), '')}", "preprocess_spec_id": f"pending:{src.get((n['id'], 'spec'), '')}",
                "model_id": p["model_id"], "params": p.get("params") or {}, "primary_metric": p["primary_metric"],
                "budget": p.get("budget"), "task": task}
        reqs.append((n["id"], body))
    return upstream_issues("training", "E2", "/training/validate", reqs)


def registry_entry(model_version_id: str) -> Optional[Dict[str, Any]]:
    """E2 registry entry, or None when E2 is not configured or unreachable."""
    if E2_SERVICE_URL:
        try:
            r = httpx.get(f"{E2_SERVICE_URL}/models/registry/{model_version_id}", timeout=2.0)
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError as e:
            logger.warning(f"E2 registry lookup failed for {model_version_id}: {e}")
    return None


# -------------------------------------------------------------
# Helpers
# -------------------------------------------------------------
def get_version_or_404(version_id: str) -> Dict[str, Any]:
    v = VERSIONS_DB.get(version_id)
    if not v:
        raise not_found("Version de workflow", version_id)
    return v


def project_of_version(v: Dict[str, Any]) -> str:
    return WORKFLOWS_DB[v["workflow_id"]]["project_id"]


def lineage_ids(version_id: str) -> set:
    """The version and all of its ancestors."""
    out, cur = set(), version_id
    while cur and cur not in out:
        out.add(cur)
        cur = (VERSIONS_DB.get(cur) or {}).get("parent_version_id")
    return out


def snapshot_components(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Code of every custom.* component the spec uses, frozen at version creation: editing a component in the admin
    service later must not change what an old version runs or exports."""
    types = {n["type"] for n in spec.get("nodes") or [] if str(n.get("type", "")).startswith("custom.")}
    if not types:
        return {}
    admin_catalog.sync(CATALOG)
    return {t: c for t in sorted(types) if (c := admin_catalog.component(t))}


def audit(action: str, project_id: Optional[str], subject: Dict[str, Any], **details: Any) -> None:
    """AuditEvent journal (spec AuditAction): who did what, on which object. Never blocks the request."""
    try:
        aid = f"aud_{uuid.uuid4().hex[:12]}"
        AUDIT_DB[aid] = {"id": aid, "action": action, "project_id": project_id, "actor": auth.current_user(),
                                                    "subject": subject, "details": details, "ts": iso(now_utc())}
    except Exception:  # noqa: BLE001 - the journal must not break the action it records
        logger.exception("audit write failed for %s", action)


def readiness_of(v: Dict[str, Any]) -> str:
    """Derived, never stored: validated = a validation without error exists for this content_hash and catalog version;
    approved = validated and the active approvals cover what the policy requires."""
    spec = v["spec"]
    ok = any(a["action"] == "validation_run" and a["subject"].get("id") == v["id"]
             and a["details"].get("content_hash") == v["content_hash"] and a["details"].get("status") != "error"
             and a["details"].get("catalog_version") == spec.get("catalog_version")
             for a in AUDIT_DB.values())
    if not ok:
        return "draft"
    pid = project_of_version(v)
    chosen = [a for a in APPROVALS_DB.values() if a["project_id"] == pid]
    lin = lineage_ids(v["id"])
    with admin_catalog.lock:
        missing = missing_requirements(spec, project_mode(pid), chosen, v["content_hash"],
                                       lambda a: a["workflow_version_id"] in lin, CATALOG)
    return "validated" if missing else "approved"


def with_readiness(v: Dict[str, Any]) -> Dict[str, Any]:
    return {**v, "readiness": readiness_of(v)}


def version_meta(v: Dict[str, Any]) -> WorkflowVersionMeta:
    return WorkflowVersionMeta(**{k: val for k, val in with_readiness(v).items() if k != "spec"})


def dump_spec(spec) -> Dict[str, Any]:
    # by_alias keeps the contract key "from" on edges (otherwise "from_" changes the content hash);
    # exclude_none drops unset optional fields (e.g. metadata.goal_id) that the client never sent.
    return spec.model_dump(by_alias=True, exclude_none=True)


# -------------------------------------------------------------
# Health Checks
# -------------------------------------------------------------
@app.get("/health/live", tags=["Health"])
def health_live():
    return {"status": "ok", "service": "e4-studio-service", "timestamp": iso(now_utc())}


@app.get("/health/ready", tags=["Health"])
def health_ready():
    db_health = check_db_health()
    is_ready = db_health.get("status") == "connected"
    return JSONResponse(
        status_code=200 if is_ready else 503,
        content={"status": "ready" if is_ready else "degraded", "service": "e4-studio-service", "database": db_health, "executor": "ready"}
    )


# -------------------------------------------------------------
# Catalog & Templates
# -------------------------------------------------------------
@app.get("/catalog/node-types", tags=["Catalog"])
def get_node_types():
    admin_catalog.sync(CATALOG)  # + custom.* components declared in the admin service
    with admin_catalog.lock:
        node_types = [NodeType(**n) for n in CATALOG.values()]
    return {"catalog_version": contracts.CATALOG_VERSION, "node_types": node_types}


@app.get("/catalog/pipeline-types", tags=["Catalog"])
def get_pipeline_types():
    """Types de pipeline pris en charge (rôles de colonnes, métriques, étapes, gabarits)."""
    return {"catalog_version": contracts.CATALOG_VERSION, "pipeline_types": list(contracts.PIPELINE_TYPES.values())}


@app.get("/catalog/templates", response_model=List[Template], tags=["Catalog"])
def get_templates():
    return [Template(**t) for t in STARTER_TEMPLATES]


# -------------------------------------------------------------
# Workflow Management & Versioning
# -------------------------------------------------------------
@app.get("/workflows", response_model=List[WorkflowRow], tags=["Workflows"])
def list_workflows(project_id: Optional[str] = None):
    res = []
    for w in WORKFLOWS_DB.values():
        if project_id and w["project_id"] != project_id:
            continue
        v = VERSIONS_DB.get(w["latest_version_id"])
        if v is None:
            continue
        v_count = sum(1 for x in VERSIONS_DB.values() if x["workflow_id"] == w["id"])
        res.append(WorkflowRow(**w, latest=version_meta(v), versions_count=v_count))
    return res


@app.post("/workflows", status_code=status.HTTP_201_CREATED, tags=["Workflows"])
def create_workflow(req: WorkflowCreateRequest):
    name = req.name.strip()
    if not name:
        raise api_error(400, "BAD_REQUEST", "Le nom du workflow est requis.")
    wf_id = f"wf_{uuid.uuid4().hex[:8]}"
    v_id = f"wfv_{uuid.uuid4().hex[:8]}"
    now = iso(now_utc())
    raw_spec = dump_spec(req.spec)
    chash = compute_canonical_hash(raw_spec)

    WORKFLOWS_DB[wf_id] = {"id": wf_id, "project_id": req.project_id, "name": name,
                           "created_at": now, "latest_version_id": v_id}
    VERSIONS_DB[v_id] = {
        "id": v_id,
        "workflow_id": wf_id,
        "parent_version_id": None,
        "content_hash": chash,
        "author": {"type": "user", "id": auth.current_user()} if req.origin == "human" else {"type": "assistant", "id": "e3-assistant"},
        "created_at": now,
        "origin": req.origin,
        "readiness": "draft",
        "label": "Version 1",
        "spec": raw_spec,
        "component_snapshots": snapshot_components(raw_spec),
    }
    return {"workflow_id": wf_id, "version_id": v_id, "content_hash": chash}


def dataset_version(version_id: Optional[str]) -> Optional[Dict[str, Any]]:
    """Schéma et projet d'une version de dataset (E1). None si E1 n'est pas configuré ou injoignable."""
    if not version_id or not E1_SERVICE_URL:
        return None
    try:
        r = httpx.get(f"{E1_SERVICE_URL}/dataset-versions/{version_id}", timeout=2.0)
        if r.status_code == 200:
            return r.json()
    except httpx.HTTPError as e:
        logger.warning(f"E1 dataset lookup failed for {version_id}: {e}")
    return None


@app.post("/workflows/from-template", status_code=status.HTTP_201_CREATED, tags=["Workflows"])
def create_from_template(p: Dict[str, Any]):
    template_id = p.get("template_id")
    tpl = next((t for t in STARTER_TEMPLATES if t["id"] == template_id), None)
    if tpl is None:
        raise not_found("Modèle de workflow", template_id)
    task = p.get("task") or tpl.get("task") or "classification"
    if task not in contracts.PIPELINE_TYPES:
        raise api_error(400, "BAD_REQUEST", f"Type de pipeline inconnu : {task}")
    params = p.get("params") or {}
    dsv = params.get("dataset_version_id") or p.get("dataset_version_id")
    target = params.get("target") or p.get("target")
    version = dataset_version(dsv)
    project_id = p.get("project_id") or (version or {}).get("project_id")
    if not project_id:
        raise api_error(400, "BAD_REQUEST", "project_id requis.")
    origin = p.get("origin") if p.get("origin") in ("human", "ai") else "human"
    # Quick training sends the model picked in the form and its hyperparameters (in params, beside the template's own keys).
    model_id = p.get("model_id") if template_id == "quick_train" else None
    model_params = {k: v for k, v in params.items() if k not in ("dataset_version_id", "target", "task")}
    if version or task != "classification" or template_id in ("full_pipeline", "quick_train"):
        spec = contracts.build_template_spec(task, dsv or "", (version or {}).get("schema") or [], target=target,
                                             metric=p.get("primary_metric"), origin=origin, goal_id=p.get("goal_id"),
                                             model_name=p.get("model_name"), full=template_id != "quick_train",
                                             model_id=model_id, model_params=model_params)
        if target and not (version or {}).get("schema"):
            # Sans schéma (E1 injoignable) : la cible indiquée reste appliquée au split et aux métadonnées.
            spec["metadata"]["target"] = target
            next(n for n in spec["nodes"] if n["type"] == "data.split")["params"]["target"] = target
    else:
        spec = json.loads(json.dumps(DEFAULT_SPEC))
        if dsv:
            spec["nodes"][0]["params"]["dataset_version_id"] = dsv
        if target:
            spec["metadata"]["target"] = target
            spec["nodes"][1]["params"]["target"] = target
    req = WorkflowCreateRequest(project_id=project_id, name=p.get("name") or tpl["label"], spec=spec, origin=origin)
    return create_workflow(req)


@app.get("/workflows/{id}", tags=["Workflows"])
def get_workflow(id: str):
    wf = WORKFLOWS_DB.get(id)
    if not wf:
        raise not_found("Workflow", id)
    versions = [version_meta(v) for v in VERSIONS_DB.values() if v["workflow_id"] == id]
    return {"workflow": Workflow(**wf), "versions": versions}


@app.patch("/workflows/{id}", response_model=Workflow, tags=["Workflows"])
def rename_workflow(id: str, body: Dict[str, Any] = Body(...)):
    wf = WORKFLOWS_DB.get(id)
    if not wf:
        raise not_found("Workflow", id)
    name = str(body.get("name") or "").strip()
    if not name:
        raise api_error(400, "BAD_REQUEST", "Le nom ne peut pas être vide.")
    wf = {**wf, "name": name}
    WORKFLOWS_DB[id] = wf
    return Workflow(**wf)


@app.delete("/workflows/{id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Workflows"])
def delete_workflow(id: str):
    """Blocked while executions of the workflow exist (delete them first). Its versions and approvals go with it."""
    if id not in WORKFLOWS_DB:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    n = sum(1 for e in EXECUTIONS_DB.values() if e["workflow_id"] == id)
    if n:
        raise api_error(409, "IN_USE", f"{n} exécution(s) de ce workflow existent : supprimez-les d'abord.", {"executions": n})
    v_ids = [k for k, v in VERSIONS_DB.items() if v["workflow_id"] == id]
    for k, a in list(APPROVALS_DB.items()):
        if a.get("workflow_version_id") in v_ids:
            del APPROVALS_DB[k]
    for k in v_ids:
        del VERSIONS_DB[k]
    del WORKFLOWS_DB[id]
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/workflows/{wf}/versions/{v}", response_model=WorkflowVersion, tags=["Workflows"])
def get_version(wf: str, v: str):
    ver = VERSIONS_DB.get(v)
    if not ver or ver["workflow_id"] != wf:
        raise not_found("Version", v)
    return WorkflowVersion(**with_readiness(ver))


@app.post("/workflows/{wf}/versions", status_code=status.HTTP_201_CREATED, tags=["Workflows"])
def create_version(wf: str, req: WorkflowVersionCreateRequest):
    wf_obj = WORKFLOWS_DB.get(wf)
    if not wf_obj:
        raise not_found("Workflow", wf)

    parent_ver = None
    if req.parent_version_id:
        parent_ver = VERSIONS_DB.get(req.parent_version_id)
        if parent_ver is None or parent_ver["workflow_id"] != wf:
            raise not_found("Version parente", req.parent_version_id)

    raw_spec = dump_spec(req.spec)
    chash = compute_canonical_hash(raw_spec)
    if parent_ver and parent_ver["content_hash"] == chash:
        return {"version_id": parent_ver["id"], "content_hash": chash, "unchanged": True}

    v_id = f"wfv_{uuid.uuid4().hex[:8]}"
    n = sum(1 for x in VERSIONS_DB.values() if x["workflow_id"] == wf) + 1
    VERSIONS_DB[v_id] = {
        "id": v_id,
        "workflow_id": wf,
        "parent_version_id": req.parent_version_id,
        "content_hash": chash,
        "author": {"type": "user", "id": auth.current_user()} if req.origin == "human" else {"type": "assistant", "id": "e3-assistant"},
        "created_at": iso(now_utc()),
        "origin": req.origin,
        "readiness": "draft",
        "label": req.label or f"Version {n}",
        "spec": raw_spec,
        "component_snapshots": snapshot_components(raw_spec),
    }
    WORKFLOWS_DB.patch(wf, latest_version_id=v_id)
    return {"version_id": v_id, "content_hash": chash, "unchanged": False}


def _flatten(d: Any, prefix: str = "") -> Dict[str, Any]:
    if isinstance(d, dict):
        out: Dict[str, Any] = {}
        for k, val in d.items():
            out.update(_flatten(val, f"{prefix}.{k}" if prefix else k))
        return out
    return {prefix: d}


@app.get("/workflows/{wf}/versions/{v}/diff", response_model=WorkflowDiff, tags=["Workflows"])
def diff_version(wf: str, v: str, against: str):
    cur, base = VERSIONS_DB.get(v), VERSIONS_DB.get(against)
    if not cur or cur["workflow_id"] != wf:
        raise not_found("Version", v)
    if not base or base["workflow_id"] != wf:
        raise not_found("Version", against)
    cn = {n["id"]: n for n in cur["spec"]["nodes"]}
    bn = {n["id"]: n for n in base["spec"]["nodes"]}
    changed = []
    for nid in sorted(set(cn) & set(bn)):
        a = _flatten({k: x for k, x in bn[nid].items() if k != "ui"})
        b = _flatten({k: x for k, x in cn[nid].items() if k != "ui"})
        changes = [NodeDiffChange(path=p, before=a.get(p), after=b.get(p))
                   for p in sorted(set(a) | set(b)) if a.get(p) != b.get(p)]
        if changes:
            changed.append(NodeDiff(id=nid, changes=changes))
    ce = {e["id"] for e in cur["spec"]["edges"]}
    be = {e["id"] for e in base["spec"]["edges"]}
    return WorkflowDiff(against=against, nodes_added=sorted(set(cn) - set(bn)), nodes_removed=sorted(set(bn) - set(cn)),
                        nodes_changed=changed, edges_added=sorted(ce - be), edges_removed=sorted(be - ce))


def build_report(ver: Dict[str, Any], approvals: Optional[List[Dict[str, Any]]] = None,
                 mode: Optional[str] = None) -> ValidationReport:
    spec = ver["spec"]
    admin_catalog.sync(CATALOG)  # custom components and metrics declared in the admin service
    project_id = project_of_version(ver)
    mode = mode or project_mode(project_id)
    if approvals is None:
        approvals = [a for a in APPROVALS_DB.values() if a["project_id"] == project_id]
    lin = lineage_ids(ver["id"])
    caps = budget_caps()
    with admin_catalog.lock:  # E1/E2 calls (caps above, validation below) stay outside the lock
        s_issues = structure_issues(spec, CATALOG, caps)  # V1-V11, same rules as the web client
        p_issues = policy_issues(spec, mode, approvals, ver["content_hash"],
                                 lambda a: a["workflow_version_id"] in lin, CATALOG)
    meta = spec.get("metadata") or {}
    needs_target = any(r["role"] == "target" and r["required"] for r in contracts.pipeline_type(meta.get("task"))["roles"])
    t_issues = [] if meta.get("target") or not needs_target else [{"code": "T_NO_TARGET", "severity": "warning",
                                                                   "message": "Aucune colonne cible définie dans metadata.target."}]
    t_issues += training_issues(spec)
    d_issues = data_issues(spec)
    layers = [
        ValidationLayer(layer="structure", status=layer_status(s_issues), issues=[ValidationIssue(**i) for i in s_issues]),
        ValidationLayer(layer="data", status=layer_status(d_issues), issues=[ValidationIssue(**i) for i in d_issues]),
        ValidationLayer(layer="training", status=layer_status(t_issues), issues=[ValidationIssue(**i) for i in t_issues]),
        ValidationLayer(layer="policy", status=layer_status(p_issues), issues=[ValidationIssue(**i) for i in p_issues]),
    ]
    overall = layer_status([i.model_dump() for layer in layers for i in layer.issues])
    return ValidationReport(subject={"kind": "WorkflowVersion", "id": ver["id"]}, content_hash=ver["content_hash"],
                            status=overall, layers=layers, created_at=iso(now_utc()))


@app.post("/workflows/{wf}/versions/{v}/validate", response_model=ValidationReport, tags=["Workflows"])
@app.get("/workflows/{wf}/versions/{v}/validation", response_model=ValidationReport, tags=["Workflows"])
def validate_version(wf: str, v: str):
    ver = VERSIONS_DB.get(v)
    if not ver or ver["workflow_id"] != wf:
        raise not_found("Version", v)
    report = build_report(ver)
    audit("validation_run", project_of_version(ver), {"kind": "WorkflowVersion", "id": ver["id"]}, content_hash=ver["content_hash"],
          catalog_version=ver["spec"].get("catalog_version"), status=report.status)
    return report


# -------------------------------------------------------------
# Approvals
# -------------------------------------------------------------
@app.get("/approvals", response_model=List[Approval], tags=["Approvals"])
def list_approvals(workflow_version_id: Optional[str] = None):
    return [Approval(**a) for a in APPROVALS_DB.values()
            if not workflow_version_id or a["workflow_version_id"] == workflow_version_id]


@app.post("/approvals", status_code=status.HTTP_201_CREATED, tags=["Approvals"])
def create_approval(req: ApprovalCreateRequest):
    ver = get_version_or_404(req.workflow_version_id)
    project_id = project_of_version(ver)
    mode = project_mode(project_id)
    classes = req.operation_classes
    if not classes:
        raise api_error(400, "VALIDATION", "operation_classes requis.")
    if "L3" in classes:
        if req.method != "explicit_click":
            raise api_error(403, "L3_REQUIRES_CLICK", "Une approbation L3 exige un clic explicite de l'utilisateur.")
        if not req.node_ids:
            raise api_error(400, "VALIDATION", "Une approbation L3 est individuelle : node_ids requis.")
    if "L2" in classes and mode == "guided" and not req.node_ids:
        raise api_error(400, "VALIDATION", "Mode Guidé : une approbation par étape (node_ids requis).")
    scope = "version"
    budget = req.budget.model_dump() if req.budget else None
    if mode == "auto" and "L2" in classes and "L3" not in classes:
        if not budget:
            raise api_error(400, "BUDGET_REQUIRED", "Mode Auto : un budget (essais, durée, nombre de modèles) est requis.")
        caps = budget_caps()
        if any(budget.get(k, 0) > caps[k] for k in caps if k in budget):
            raise api_error(400, "BUDGET_EXCEEDED", "Le budget dépasse les plafonds de GET /training/resources.", caps)
        scope = "version" if req.scope == "version" else "lineage"

    now = now_utc()
    appr = Approval(
        id=f"appr_{uuid.uuid4().hex[:8]}",
        project_id=project_id,
        user_id=auth.current_user(),
        workflow_version_id=ver["id"],
        content_hash=ver["content_hash"],
        scope=scope,
        operation_classes=classes,
        node_ids=req.node_ids,
        budget=req.budget,
        mode=mode,
        method=req.method,
        expires_at=iso(now + datetime.timedelta(hours=APPROVAL_TTL_HOURS)),
        status="active",
        created_at=iso(now),
    )
    APPROVALS_DB[appr.id] = appr.model_dump()
    audit("approval_created", project_id, {"kind": "Approval", "id": appr.id}, workflow_version_id=ver["id"],
          operation_classes=classes, method=req.method, scope=scope)
    return {"approval_id": appr.id, "approval": appr}


@app.post("/approvals/{id}/revoke", response_model=Approval, tags=["Approvals"])
def revoke_approval(id: str):
    a = APPROVALS_DB.get(id)
    if not a:
        raise not_found("Approbation", id)
    if a["status"] != "active":
        raise api_error(409, "APPROVAL_NOT_ACTIVE", f"Approbation déjà {a['status']}.")
    out = Approval(**APPROVALS_DB.patch(id, status="revoked"))
    audit("approval_revoked", a["project_id"], {"kind": "Approval", "id": id}, workflow_version_id=a["workflow_version_id"])
    return out


# -------------------------------------------------------------
# Executions Engine & Server-Sent Events (SSE)
# -------------------------------------------------------------
def reusable_runs(ver: Dict[str, Any], reuse_from: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """Succeeded node runs by content key: those of reuse_from, plus every eval.final_test of the workflow
    (the test set is used once: an existing final evaluation is returned, never recomputed)."""
    out: Dict[str, Dict[str, Any]] = {}
    for e in EXECUTIONS_DB.values():
        if e["workflow_id"] != ver["workflow_id"]:
            continue
        for r in e["node_runs"]:
            if r["status"] == "succeeded" and r.get("key") and (e["id"] == reuse_from or r.get("node_type") == "eval.final_test"):
                out.setdefault(r["key"], r)
    return out


def _create_execution(req: ExecutionCreateRequest) -> Dict[str, Any]:
    ver = get_version_or_404(req.workflow_version_id)
    project_id = project_of_version(ver)
    mode = project_mode(project_id)

    approvals = {i: APPROVALS_DB.get(i) for i in req.approval_ids}
    unknown = [i for i, a in approvals.items() if a is None]
    if unknown:
        raise not_found("Approbation", unknown[0])
    chosen = [a for a in approvals.values() if a["project_id"] == project_id]

    report = build_report(ver, approvals=chosen, mode=mode)
    if any(layer.layer != "policy" and layer.status == "error" for layer in report.layers):
        raise api_error(422, "VALIDATION_FAILED", "Le workflow comporte des erreurs de validation : exécution refusée.",
                        report.model_dump())

    lin = lineage_ids(ver["id"])
    with admin_catalog.lock:
        missing = missing_requirements(ver["spec"], mode, chosen, ver["content_hash"],
                                       lambda a: a["workflow_version_id"] in lin, CATALOG)
    if missing:
        raise api_error(403, "APPROVAL_REQUIRED", "Approbations manquantes ou invalides pour ce content_hash.",
                        {"missing": [{"operation_class": m["operation_class"], "node_ids": m["node_ids"], "kind": m["kind"]}
                                     for m in missing]})
    if req.reuse_from_execution_id:
        src = EXECUTIONS_DB.get(req.reuse_from_execution_id)
        if src is None:
            raise not_found("Exécution", req.reuse_from_execution_id)
        if src["workflow_id"] != ver["workflow_id"]:
            raise api_error(400, "BAD_REQUEST", "reuse_from_execution_id doit être une exécution du même workflow.")

    spec, keys = ver["spec"], node_keys(ver["spec"])
    budgets = [a["budget"] for a in chosen if a.get("budget")]
    limits = {k: min(b[k] for b in budgets) for k in ("trials", "max_minutes")} if budgets else {}
    exec_id = f"exec_{uuid.uuid4().hex[:8]}"
    EXECUTIONS_DB[exec_id] = {
        "id": exec_id,
        "workflow_id": ver["workflow_id"],
        "workflow_version_id": ver["id"],
        "project_id": project_of_version(ver),
        "content_hash": ver["content_hash"],
        "approval_ids": req.approval_ids,
        "component_snapshots": ver.get("component_snapshots") or {},
        "status": "queued",
        "reuse_from": req.reuse_from_execution_id,
        "node_runs": [{"node_id": n["id"], "node_type": n["type"], "key": keys[n["id"]], "attempt": 1, "status": "pending",
                       "cached": False, "progress": 0.0, "job_ref": None, "error": None, "result_refs": [],
                       "started_at": None, "finished_at": None} for n in spec["nodes"]],
        "events": [],
        "created_at": iso(now_utc()),
        "finished_at": None,
        "requested_by": auth.current_user(),
    }
    # Individual L3 approvals are consumed on use.
    for a in chosen:
        if "L3" in a["operation_classes"]:
            APPROVALS_DB.patch(a["id"], status="expired")
    audit("execution_requested", project_id, {"kind": "Execution", "id": exec_id}, workflow_version_id=ver["id"],
          approval_ids=req.approval_ids, reuse_from=req.reuse_from_execution_id)
    EXECUTOR.start(exec_id, spec, limits, reusable_runs(ver, req.reuse_from_execution_id))
    return {"execution_id": exec_id}


@app.post("/executions", status_code=status.HTTP_202_ACCEPTED, tags=["Executions"])
def create_execution(req: ExecutionCreateRequest, idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    return idempotent("execution", idempotency_key, req.model_dump(), lambda: _create_execution(req))


@app.get("/executions", response_model=List[Execution], tags=["Executions"])
def list_executions(workflow_id: Optional[str] = None, project_id: Optional[str] = None):
    projects = {w["id"]: w["project_id"] for w in WORKFLOWS_DB.values()}
    return [Execution(**e) for e in EXECUTIONS_DB.values()
            if (not workflow_id or e["workflow_id"] == workflow_id)
            and (not project_id or projects.get(e["workflow_id"]) == project_id)]


@app.get("/executions/{id}", response_model=Execution, tags=["Executions"])
def get_execution(id: str):
    e = EXECUTIONS_DB.get(id)
    if not e:
        raise not_found("Exécution", id)
    return Execution(**e)


@app.post("/executions/{id}/cancel", response_model=Execution, tags=["Executions"])
def cancel_execution(id: str):
    """Idempotent: active jobs are cancelled on E2, running nodes become cancelled and pending ones skipped."""
    if id not in EXECUTIONS_DB:
        raise not_found("Exécution", id)
    try:
        return Execution(**EXECUTOR.cancel(id))
    except AlreadyFinished:
        raise api_error(409, "ALREADY_FINISHED", "Exécution déjà terminée.")


@app.delete("/executions/{id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Executions"])
def delete_execution(id: str):
    """A running execution must be cancelled first. Runs it produced stay in E2."""
    e = EXECUTIONS_DB.get(id)
    if e is None:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    if e["status"] not in TERMINAL:
        raise api_error(409, "EXECUTION_ACTIVE", "Exécution en cours : annulez-la avant de la supprimer.")
    del EXECUTIONS_DB[id]
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/executions/{id}/events", tags=["Executions"])
async def stream_execution_events(id: str, request: Request):
    """Live Server-Sent Events (node_status, execution_status). Resumes after Last-Event-ID with no loss or duplicate."""
    if await run_in_threadpool(EXECUTIONS_DB.get, id) is None:
        raise not_found("Exécution", id)
    try:
        last_id = int(request.headers.get("last-event-id") or request.query_params.get("last-event-id") or 0)
    except ValueError:
        last_id = 0

    async def event_generator():
        sent = last_id
        while True:
            e = await run_in_threadpool(EXECUTIONS_DB.__getitem__, id)
            for ev in e.get("events", []):
                if ev["id"] > sent:
                    sent = ev["id"]
                    yield f"id: {ev['id']}\nevent: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
            # The final execution_status is written together with the terminal status: nothing can follow it.
            if e["status"] in TERMINAL or await request.is_disconnected():
                return
            await asyncio.sleep(SSE_POLL_INTERVAL)

    return StreamingResponse(event_generator(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# -------------------------------------------------------------
# Exports & Promotions
# -------------------------------------------------------------
def expected_metrics(nodes: List[Dict[str, Any]], e: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Validation metric E2 recorded for each train.model run of the execution (what a re-run must give back)."""
    out: Dict[str, Dict[str, Any]] = {}
    by_id = {r["node_id"]: r for r in e["node_runs"]}
    for n in nodes:
        run = next((x["ref"] for x in (by_id.get(n["id"]) or {}).get("result_refs") or [] if x["port"] == "run"), None)
        metric = (n.get("params") or {}).get("primary_metric")
        if n["type"] != "train.model" or not run or not metric:
            continue
        try:
            value = (adapters.run_metrics(run).get("metrics") or {}).get(metric)
        except adapters.AdapterError as err:
            logger.warning("Expected metric of %s unavailable: %s %s", run, err.code, err.message)
            continue
        if isinstance(value, (int, float)):
            out[n["id"]] = {"metric": metric, "value": value, "run_id": run}
    return out


def _export_base(exp_id: str, ver: Dict[str, Any], e: Dict[str, Any], include_data: bool) -> Dict[str, Any]:
    nodes = ver["spec"]["nodes"]
    refs: Dict[str, List[str]] = {}
    for r in e["node_runs"]:
        for x in r.get("result_refs") or []:
            refs.setdefault(x["port"], []).append(x["ref"])
    artifacts = [{"ref": ref, "checksum": "", "included": False} for port in ("run", "best", "board", "version") for ref in refs.get(port, [])]
    limitations = ["Les scripts re-jouent les étapes data.* et train.model contre E1/E2 (services joignables requis) : le bundle n'embarque "
                   "ni les données ni les modèles. train.tune, eval.compare, eval.final_test (usage unique) et model.register ne sont pas re-exécutés.",
                   "Dépendances verrouillées provisoires, en attendant le lockfile d'entraînement d'E2."]
    if not refs.get("split"):
        limitations.append("Référence absente : aucun split produit par cette exécution.")
    if not refs.get("spec"):
        limitations.append("Référence absente : aucune spécification de prétraitement produite par cette exécution.")
    if artifacts:
        limitations.append("Checksums des artefacts non fournis par E2 : artefacts référencés, non inclus.")
    if include_data:
        limitations.append("include_data demandé (approbation L3 consommée) : les données ne sont pas encore copiées, "
                           "E1 ne fournit pas l'export des fichiers. Seules les références sont incluses.")
    expected = expected_metrics(nodes, e)
    train_nodes = [n["id"] for n in nodes if n["type"] == "train.model"]
    if train_nodes and len(expected) < len(train_nodes):
        limitations.append("Métrique attendue indisponible pour " + ", ".join(sorted(set(train_nodes) - set(expected)))
                           + " (E2 injoignable ou run inconnu) : la reproductibilité de ces modèles n'est pas vérifiable.")
    return {
        "expected_metrics": expected,
        "export_id": exp_id,
        "workflow_version_id": ver["id"],
        "content_hash": ver["content_hash"],
        "execution_id": e["id"],
        "status": "succeeded",
        "dataset_refs": [n["params"]["dataset_version_id"] for n in nodes
                         if n["type"] == "data.dataset" and (n.get("params") or {}).get("dataset_version_id")],
        "split_refs": refs.get("split", []),
        "preprocess_spec": (refs.get("spec") or [""])[0],
        "model_configs": [{"node_id": n["id"], "model_id": (n.get("params") or {}).get("model_id"), **((n.get("params") or {}).get("params") or {})}
                          for n in nodes if n["type"].startswith("train.")],
        "seeds": sorted({(n.get("params") or {})["seed"] for n in nodes if isinstance((n.get("params") or {}).get("seed"), int)}) or [42],
        "artifacts": artifacts,
        "limitations": limitations,
        "bundle_uri": f"/exports/{exp_id}/bundle",
    }


def _create_export(req: ExportCreateRequest) -> Dict[str, Any]:
    e = EXECUTIONS_DB.get(req.execution_id)
    if not e:
        raise not_found("Exécution", req.execution_id)
    if e["status"] != "succeeded":
        raise api_error(409, "EXECUTION_NOT_SUCCEEDED", "Seule une exécution réussie peut être exportée.")
    ver = get_version_or_404(e["workflow_version_id"])
    if req.include_data:
        a = APPROVALS_DB.get(req.approval_id or "")
        if (not a or a["status"] != "active" or "L3" not in a["operation_classes"]
                or a["workflow_version_id"] != ver["id"] or "export" not in (a.get("node_ids") or [])):
            raise api_error(403, "APPROVAL_REQUIRED",
                            "L'inclusion de données dans un export exige une approbation L3 individuelle (node_ids = [\"export\"]).")
        APPROVALS_DB.patch(a["id"], status="expired")  # consumed
    exp_id = f"exp_{uuid.uuid4().hex[:8]}"
    _, manifest = export_bundle.build(_export_base(exp_id, ver, e, req.include_data), ver, e)
    EXPORTS_DB[exp_id] = manifest
    audit("export_created", project_of_version(ver), {"kind": "Export", "id": exp_id}, execution_id=e["id"], include_data=req.include_data)
    return {"export_id": exp_id}


@app.post("/exports", status_code=status.HTTP_202_ACCEPTED, tags=["Exports"])
def create_export(req: ExportCreateRequest, idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    return idempotent("export", idempotency_key, req.model_dump(), lambda: _create_export(req))


@app.post("/exports/{id}/verify", response_model=ExportManifest, tags=["Exports"])
def verify_export(id: str):
    """Reproducibility proof: runs the bundle's scripts against E1/E2 and compares each re-trained model's main metric
    with the recorded one. The result is stored in the manifest (reproducibility)."""
    m = EXPORTS_DB.get(id)
    if not m:
        raise not_found("Export", id)
    files, _ = export_bundle.build(m, get_version_or_404(m["workflow_version_id"]), EXECUTIONS_DB[m["execution_id"]])
    env = {"E1_SERVICE_URL": adapters.URLS.get("E1", ""), "E2_SERVICE_URL": adapters.URLS.get("E2", ""),
           "AISTUDIO_SERVICE_TOKEN": adapters.SERVICE_TOKEN}
    if not env["E1_SERVICE_URL"] or not env["E2_SERVICE_URL"]:
        raise api_error(409, "UPSTREAM_NOT_CONFIGURED", "E1_SERVICE_URL et E2_SERVICE_URL sont requis pour vérifier la reproductibilité.")
    result = reproduce.verify(files, m, env)
    result["verified_at"] = iso(now_utc())
    EXPORTS_DB.patch(id, reproducibility=result)
    ver = get_version_or_404(m["workflow_version_id"])
    audit("export_verified", project_of_version(ver), {"kind": "Export", "id": id}, status=result["status"])
    return ExportManifest(**EXPORTS_DB[id])


@app.get("/exports/{id}/bundle", tags=["Exports"])
def download_export(id: str):
    """The zip is rebuilt deterministically from the stored manifest, version and execution, then checked."""
    m = EXPORTS_DB.get(id)
    if not m:
        raise not_found("Export", id)
    files, rebuilt = export_bundle.build(m, get_version_or_404(m["workflow_version_id"]), EXECUTIONS_DB[m["execution_id"]])
    if rebuilt["integrity"] != m["integrity"]:
        raise api_error(500, "EXPORT_INTEGRITY", "Le bundle reconstruit ne correspond plus au manifeste (gabarits modifiés ?).")
    return Response(export_bundle.zip_bytes(files), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{id}.zip"'})


@app.get("/exports/{id}", response_model=ExportManifest, tags=["Exports"])
def get_export(id: str):
    m = EXPORTS_DB.get(id)
    if not m:
        raise not_found("Export", id)
    return ExportManifest(**m)


def registered_by(model_version_id: str) -> Optional[str]:
    """Execution whose model.register node produced this version; V8 puts it after a succeeded eval.final_test."""
    for e in EXECUTIONS_DB.values():
        for r in e["node_runs"]:
            if (r["status"] == "succeeded" and r.get("node_type") == "model.register"
                    and any(x["ref"] == model_version_id for x in r.get("result_refs") or [])):
                return e["id"]
    return None


@app.post("/registry/promotions", response_model=PromotionRecord, tags=["Registry"])
def promote_model(req: PromotionRequest):
    a = APPROVALS_DB.get(req.approval_id)
    if (not a or a["status"] != "active" or parse_ts(a["expires_at"]) < now_utc() or "L3" not in a["operation_classes"]
            or f"promote:{req.model_version_id}" not in (a.get("node_ids") or [])):
        raise api_error(403, "APPROVAL_REQUIRED",
                        "La promotion exige une approbation L3 individuelle liée à cette version de modèle "
                        "(node_ids = [\"promote:<model_version_id>\"]).")
    exec_id, entry = registered_by(req.model_version_id), registry_entry(req.model_version_id)
    if not exec_id and not (entry or {}).get("test_evaluated"):
        raise api_error(409, "MODEL_NOT_TESTED", "Seul un modèle évalué sur le jeu de test (eval.final_test) peut être promu.")
    try:
        adapters.set_alias(req.model_version_id, req.alias)
        alias_set = True
    except adapters.AdapterError as err:
        if err.code != "UPSTREAM_NOT_CONFIGURED":  # solo mode (no E2) records the promotion locally only
            raise api_error(502, "ALIAS_FAILED", f"E2 a refusé ou n'a pas pu poser l'alias : {err.message}", err.as_dict())
        alias_set = False
    rec = PromotionRecord(
        id=f"prom_{uuid.uuid4().hex[:8]}",
        model_version_id=req.model_version_id,
        model_name=(entry or {}).get("name", req.model_version_id),
        alias=req.alias,
        approval_id=a["id"],
        actor=auth.current_user(),
        checks={"test_evaluated": True, "alias_set": alias_set,
                "reproducible": bool(exec_id) and any(x["execution_id"] == exec_id and (x.get("reproducibility") or {}).get("status") == "verified"
                                                      for x in EXPORTS_DB.values())},
        created_at=iso(now_utc()),
    )
    APPROVALS_DB.patch(a["id"], status="expired")  # consumed
    PROMOTIONS_DB[rec.id] = rec.model_dump()
    audit("model_promoted", a["project_id"], {"kind": "ModelVersion", "id": req.model_version_id}, alias=req.alias, approval_id=a["id"])
    return rec


@app.get("/registry/promotions", response_model=List[PromotionRecord], tags=["Registry"])
def list_promotions(model_name: Optional[str] = None, project_id: Optional[str] = None):
    """A promotion belongs to the project of the approval it consumed."""
    return [PromotionRecord(**p) for p in reversed(PROMOTIONS_DB.values())
            if (not model_name or p["model_name"] == model_name)
            and (not project_id or (APPROVALS_DB.get(p["approval_id"]) or {}).get("project_id") == project_id)]


@app.get("/audit", tags=["Audit"])
def list_audit(project_id: Optional[str] = None, action: Optional[str] = None, limit: int = 200):
    """Journal: stored events plus execution_finished / final_test_run derived from the executions themselves."""
    projects = {w["id"]: w["project_id"] for w in WORKFLOWS_DB.values()}
    out = list(AUDIT_DB.values())
    for e in EXECUTIONS_DB.values():
        pid = projects.get(e["workflow_id"])
        if e["status"] in TERMINAL:
            out.append({"id": f"fin_{e['id']}", "action": "execution_finished", "project_id": pid, "actor": e.get("requested_by"),
                        "subject": {"kind": "Execution", "id": e["id"]}, "details": {"status": e["status"]}, "ts": e.get("finished_at")})
        for r in e["node_runs"]:
            if r.get("node_type") == "eval.final_test" and r["status"] == "succeeded" and not r.get("cached"):
                out.append({"id": f"ft_{e['id']}_{r['node_id']}", "action": "final_test_run", "project_id": pid, "actor": e.get("requested_by"),
                            "subject": {"kind": "Execution", "id": e["id"]}, "details": {"node_id": r["node_id"]}, "ts": r.get("finished_at")})
    out = [x for x in out if (not project_id or x["project_id"] == project_id) and (not action or x["action"] == action)]
    return sorted(out, key=lambda x: x.get("ts") or "", reverse=True)[:max(1, min(limit, 1000))]
