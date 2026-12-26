"""AI Studio — Admin service: component declarations shared by E1–E4.

E1 statistical tests (LaTeX formulas), E2 models / metrics / hyperparameters, E3 LLM providers (API keys encrypted,
never returned), E4 custom studio components (Python code, run only in the sandbox-runner container).
Every service and the web client read GET /admin/catalog; only E3 reads a provider's key, with the service token.
"""
import hmac
import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import httpx
from cryptography.fernet import Fernet, InvalidToken
from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import store
from .database import check_db_health, init_db
from .schemas import BUILTIN_IDS, KINDS, NAME, SLUG, ComponentTestRequest, Param, params_schema

logger = logging.getLogger(__name__)

SECRET_KEY = os.getenv("ADMIN_SECRET_KEY", "")        # Fernet key: encrypts LLM API keys at rest
SERVICE_TOKEN = os.getenv("ADMIN_SERVICE_TOKEN", "")  # lets E3 read a provider's API key
SANDBOX_URL = os.getenv("SANDBOX_URL", "")
SANDBOX_TOKEN = os.getenv("SANDBOX_TOKEN", "")
TEST_TIMEOUT_S = 10.0


def _fernet() -> Optional[Fernet]:
    try:
        return Fernet(SECRET_KEY.encode()) if SECRET_KEY else None
    except (ValueError, TypeError):
        logger.error("ADMIN_SECRET_KEY is not a valid Fernet key: API keys cannot be stored.")
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if not _fernet():
        logger.warning("ADMIN_SECRET_KEY missing or invalid: LLM API keys cannot be stored until it is set.")
    yield


app = FastAPI(title="AI Studio - Admin Service", version="1.0.0", lifespan=lifespan,
              description="Component declarations shared by E1–E4 (tests, models, metrics, LLM providers, studio components).")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ uniform ApiError {code, message, details, request_id}
def _rid() -> str:
    return f"req_{uuid.uuid4().hex[:8]}"


def api_error(code_status: int, code: str, message: str, details: Any = None) -> HTTPException:
    return HTTPException(status_code=code_status, detail={"code": code, "message": message, "details": details})


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    d = exc.detail if isinstance(exc.detail, dict) and "code" in exc.detail else {"code": "ERROR", "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content={"details": None, **d, "request_id": _rid()})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"code": "VALIDATION_ERROR", "message": "Requête invalide.",
                                                  "details": {"errors": _errors(exc.errors())}, "request_id": _rid()})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"code": "INTERNAL", "message": "Erreur interne du service.",
                                                  "details": None, "request_id": _rid()})


def _errors(errs) -> list:
    return [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in errs]


def _field_error(e: Dict[str, Any]) -> str:
    """One pydantic error as "field: what to correct", shown as is by the Admin page."""
    field, kind, ctx = ".".join(str(x) for x in e.get("loc", [])) or "déclaration", e.get("type", ""), e.get("ctx") or {}
    if ctx.get("pattern") in (SLUG, NAME):
        why = "minuscules, chiffres et _ seulement, en commençant par une lettre (40 caractères au plus)"
    elif kind in ("missing", "string_too_short", "too_short"):
        why = "à remplir"
    elif kind in ("string_too_long", "too_long"):
        why = f"trop long ({ctx.get('max_length')} au plus)"
    elif kind == "value_error" and ctx.get("error"):
        why = str(ctx["error"]).rstrip(".")
    else:
        why = "valeur refusée"
    return f"{field} : {why}"


# ------------------------------------------------------------------ public views (what every E and the client sees)
def _hint(enc: Optional[str]) -> Optional[str]:
    f = _fernet()
    if not enc or not f:
        return None
    try:
        return "••••" + f.decrypt(enc.encode()).decode()[-4:]
    except InvalidToken:
        return "•••• (clé illisible : ADMIN_SECRET_KEY a changé)"


def public(kind: str, d: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(d)
    if kind == "llm-providers":
        enc = d.pop("api_key_enc", None)
        d.pop("api_key", None)
        return {**d, "has_api_key": bool(enc), "api_key_hint": _hint(enc)}
    return d


def as_model_spec(d: Dict[str, Any]) -> Dict[str, Any]:
    """E2 model declaration in the shared ModelSpec shape (packages/contracts/models.json)."""
    return {"id": d["id"], "version": "1.0", "family": d.get("family", "Personnalisé"), "label": d["label"], "task": d["task"],
            "modality": "tabular", "params_schema": params_schema([Param(**p) for p in d.get("hyperparameters", [])]),
            "dependencies": d.get("dependencies", []), "determinism": "tolerance", "custom": True}


def as_node_type(d: Dict[str, Any]) -> Dict[str, Any]:
    """E4 component in the shared NodeType shape (packages/contracts/node_types/*.json), code included."""
    return {"type": f"custom.{d['id']}", "version": "1.0", "label": d["label"], "owner": "E4", "operation_class": "L2",
            "adapter": "POST sandbox-runner /run", "input_ports": d.get("input_ports", []), "output_ports": d["output_ports"],
            "params_schema": params_schema([Param(**p) for p in d.get("params", [])]), "params_doc": d.get("description") or "",
            "custom": True, "description": d.get("description"), "code": d["code"]}


def _kind(kind: str):
    if kind not in KINDS:
        raise api_error(404, "UNKNOWN_KIND", f"Type de déclaration inconnu : {kind} (possibles : {', '.join(KINDS)}).")
    return KINDS[kind]


def _parse(kind: str, body: Any):
    try:
        return _kind(kind).model_validate(body)
    except ValidationError as e:
        raise api_error(422, "VALIDATION_ERROR", f"Déclaration invalide : {' ; '.join(_field_error(x) for x in e.errors())}.",
                        {"errors": _errors(e.errors())}) from e


def _store(kind: str, decl, previous: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    data = decl.model_dump(exclude_none=True)
    if kind == "llm-providers":
        key = data.pop("api_key", None)
        enc = (previous or {}).get("api_key_enc")
        if key == "":
            enc = None
        elif key:
            f = _fernet()
            if not f:
                raise api_error(503, "SECRET_KEY_MISSING", "ADMIN_SECRET_KEY n'est pas configurée : impossible d'enregistrer une clé API.")
            enc = f.encrypt(key.encode()).decode()
        if enc:
            data["api_key_enc"] = enc
    store.put_doc(kind, decl.id, data)
    return data


# ------------------------------------------------------------------ routes
@app.get("/health/live", tags=["Health"])
def live():
    return {"status": "ok", "service": "admin-service"}


@app.get("/health/ready", tags=["Health"])
def ready():
    db = check_db_health()
    ok = db["status"] == "connected"
    return JSONResponse(status_code=200 if ok else 503, content={"status": "ready" if ok else "degraded", "service": "admin-service",
                                                                 "database": db, "secrets": bool(_fernet()), "sandbox": bool(SANDBOX_URL)})


@app.get("/admin/catalog", tags=["Catalog"])
def catalog():
    """Everything the client and E1–E4 merge into their catalogs. No secret in here."""
    return {
        "tests": store.list_docs("tests"),
        "models": [as_model_spec(d) for d in store.list_docs("models")],
        "metrics": store.list_docs("metrics"),
        "components": [as_node_type(d) for d in store.list_docs("components")],
        "llm_providers": [public("llm-providers", d) for d in store.list_docs("llm-providers")],
    }


@app.get("/admin/{kind}", tags=["Declarations"])
def list_declarations(kind: str):
    _kind(kind)
    return [public(kind, d) for d in store.list_docs(kind)]


@app.post("/admin/{kind}", status_code=status.HTTP_201_CREATED, tags=["Declarations"])
def create_declaration(kind: str, body: Dict[str, Any]):
    decl = _parse(kind, body)
    if decl.id in BUILTIN_IDS.get(kind, set()):
        raise api_error(409, "BUILTIN_ID", f"« {decl.id} » existe déjà dans le catalogue de base : choisissez un autre identifiant.")
    if store.get_doc(kind, decl.id):
        raise api_error(409, "ALREADY_EXISTS", f"« {decl.id} » est déjà déclaré.")
    return public(kind, _store(kind, decl, None))


@app.get("/admin/{kind}/{id_}", tags=["Declarations"])
def get_declaration(kind: str, id_: str):
    _kind(kind)
    d = store.get_doc(kind, id_)
    if not d:
        raise api_error(404, "NOT_FOUND", f"Déclaration introuvable : {kind}/{id_}")
    return public(kind, d)


@app.put("/admin/{kind}/{id_}", tags=["Declarations"])
def update_declaration(kind: str, id_: str, body: Dict[str, Any]):
    decl = _parse(kind, {**body, "id": id_})
    prev = store.get_doc(kind, id_)
    if not prev:
        raise api_error(404, "NOT_FOUND", f"Déclaration introuvable : {kind}/{id_}")
    return public(kind, _store(kind, decl, prev))


@app.delete("/admin/{kind}/{id_}", status_code=status.HTTP_204_NO_CONTENT, tags=["Declarations"])
def delete_declaration(kind: str, id_: str):
    _kind(kind)
    if not store.delete_doc(kind, id_):
        raise api_error(404, "NOT_FOUND", f"Déclaration introuvable : {kind}/{id_}")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/admin/llm-providers/{id_}/secret", tags=["Internal"])
def provider_secret(id_: str, authorization: Optional[str] = Header(None)):
    """Internal (E3): the decrypted API key. Requires ADMIN_SERVICE_TOKEN."""
    if not SERVICE_TOKEN:
        raise api_error(503, "SERVICE_TOKEN_MISSING", "ADMIN_SERVICE_TOKEN n'est pas configuré : lecture des clés désactivée.")
    if not hmac.compare_digest(authorization or "", f"Bearer {SERVICE_TOKEN}"):
        raise api_error(401, "UNAUTHORIZED", "Jeton de service requis.")
    d = store.get_doc("llm-providers", id_)
    if not d:
        raise api_error(404, "NOT_FOUND", f"Fournisseur introuvable : {id_}")
    enc, f = d.get("api_key_enc"), _fernet()
    if not enc:
        return {"id": id_, "api_key": None}
    if not f:
        raise api_error(503, "SECRET_KEY_MISSING", "ADMIN_SECRET_KEY n'est pas configurée.")
    try:
        return {"id": id_, "api_key": f.decrypt(enc.encode()).decode()}
    except InvalidToken as e:
        raise api_error(500, "SECRET_UNREADABLE", "Clé illisible : ADMIN_SECRET_KEY a changé depuis l'enregistrement.") from e


@app.post("/admin/components/{id_}/test", tags=["Declarations"])
def test_component(id_: str, req: ComponentTestRequest):
    """Runs the component once in the sandbox with sample inputs/params, to check it before using it in a workflow."""
    d = store.get_doc("components", id_)
    if not d:
        raise api_error(404, "NOT_FOUND", f"Composant introuvable : {id_}")
    if not SANDBOX_URL:
        raise api_error(503, "SANDBOX_NOT_CONFIGURED", "SANDBOX_URL n'est pas défini : le bac à sable n'est pas disponible.")
    try:
        r = httpx.post(f"{SANDBOX_URL}/run", timeout=TEST_TIMEOUT_S + 5,
                       headers={"Authorization": f"Bearer {SANDBOX_TOKEN}"},
                       json={"code": d["code"], "inputs": req.inputs, "params": req.params, "timeout_s": TEST_TIMEOUT_S})
    except httpx.HTTPError as e:
        raise api_error(502, "SANDBOX_UNREACHABLE", "Bac à sable injoignable.", repr(e)) from e
    if r.status_code >= 400:
        raise api_error(502, "SANDBOX_ERROR", f"Le bac à sable a répondu {r.status_code}.", r.text[:2000])
    return r.json()
