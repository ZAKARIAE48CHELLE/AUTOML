import datetime
import hmac
import json
import os
import re
import logging
import unicodedata
import threading
import uuid

import httpx
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException as StarletteHTTPException
from . import audit, goal_parser
from .knowledge_rag import KnowledgeRAG
from .memory import EMBED_MODEL, Memory, MessageEmbeddingModel, ollama_embedder, references_block
from .agent import HISTORY_MESSAGES, Agent
from .clients import ServiceClients, ServiceError
from .database import check_db_health, get_db, init_db
from .llm import LLMCancelled, LLMUnavailable, build_llm
from .models import ConversationModel, MessageModel, PlanProposalRecord, ProjectModeModel, ProposalModel
from . import workflow_builder as wb
from .tools import ToolContext, build_registry
from .tools.workflow_tools import tuning_from_text
from .schemas import (
    ChatMessage, ChatMessageRequest, ChatMessageResponse, ConversationDetail, ConversationRename, ConversationSummary,
    GoalParseRequest, GoalParseResponse, GoalSpec, ObjectiveSpec,
    PlanProposal, PlanProposalRequest, RequiredApproval, ChatApprovalRequest,
    ExplanationRequest, Explanation, ModeResponse, ModeUpdateRequest,
    AuditEvent, AuditActor, PolicyMatrixResponse, PolicyClass, PolicyMatrixRow
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # embed messages saved before the memory existed (best effort, off the request path)
    # (long timeout: the first call cold-loads the embedding model; the request path keeps a short one)
    if MEMORY.embedder is not None:
        slow = Memory(ollama_embedder(timeout=120.0))
        threading.Thread(target=lambda: logger.info(f"memory backfill: {slow.backfill(_history_entry)} messages"),
                         daemon=True).start()
    if KNOWLEDGE_RAG.embedder is not None:
        slow_kb = KnowledgeRAG(ollama_embedder(timeout=120.0))
        threading.Thread(target=lambda: logger.info(f"knowledge sync: {slow_kb.sync(CLIENTS)}"),
                         daemon=True).start()
    yield

from .contracts import _DIR as CONTRACTS_DIR, contracts
from .policy import policy

E1_SERVICE_URL = os.getenv("E1_SERVICE_URL", "")

app = FastAPI(
    title="AI Studio - E3 Agentic AI Assistant Service",
    description="Microservice responsible for LLM conversation, goal parsing, proposal generation, and governance policies",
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

def project_mode(db: Session, project_id: Optional[str]) -> str:
    """Governance mode of a project, persisted in project_modes (default: guided)."""
    row = db.get(ProjectModeModel, project_id) if project_id else None
    return row.mode if row else "guided"



# -------------------------------------------------------------
# LLM agent (Ollama by default; LLM_PROVIDER=fake|replay|ollama)
# -------------------------------------------------------------
LLM = build_llm()
# Conversation memory & Knowledge RAG (embeddings): off with the fake LLM (tests) or EMBED_MODEL=off.
_EMBEDDER = ollama_embedder() if LLM.provider != "fake" and EMBED_MODEL != "off" else None
MEMORY = Memory(_EMBEDDER)
KNOWLEDGE_RAG = KnowledgeRAG(_EMBEDDER)
REGISTRY = build_registry(KNOWLEDGE_RAG)
AGENT = Agent(LLM, REGISTRY)
CLIENTS = ServiceClients()
# Per-conversation context (current dataset / workflow), in memory for now: a new conversation starts with none.
CONVERSATION_STATE: Dict[str, Dict[str, Optional[str]]] = {}
# Words that refer back to earlier talk: only then may messages of OTHER conversations be retrieved, so older answers
# (e.g. a best run) do not steer a new request. shortcut: a word list, misses rephrasings; an LLM check if it falls short.
_RECALL = re.compile(r"\b(?:avais|avait|aviez|avions|avaient|précédent|precedent|dernière fois|derniere fois|auparavant|"
                     r"rappel|souvien|retenu|noté|tout à l['’]heure|hier|ce matin|tu as \w+|vous avez \w+|on a (?:dit|décidé|parlé|vu)|tu m'as|tu m’as|vous m'avez|conversation|"
                     r"earlier|last time|previous|remember)", re.IGNORECASE)

# -------------------------------------------------------------
# Health Checks
# -------------------------------------------------------------
@app.get("/health/live", tags=["Health"])
def health_live():
    return {"status": "ok", "service": "e3-assistant-service", "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}

@app.get("/health/ready", tags=["Health"])
def health_ready():
    db_health = check_db_health()
    is_ready = db_health.get("status") == "connected"
    # The LLM is reported honestly but does not fail readiness: read-only routes keep working without it.
    return JSONResponse(
        status_code=200 if is_ready else 503,
        content={"status": "ready" if is_ready else "degraded", "service": "e3-assistant-service", "database": db_health,
                 "llm_provider": LLM.health()}
    )


@app.get("/assistant/llm/status", tags=["Assistant"])
def llm_status():
    """Provider, model and availability of the LLM (no model load is triggered)."""
    return LLM.health()


@app.get("/assistant/tools", tags=["Assistant"])
def list_tools():
    """Typed tools the assistant may call: name, operation class, owner service, argument JSON Schema."""
    return [t.spec() for t in REGISTRY.all()]


@app.get("/assistant/knowledge/status", tags=["Knowledge"])
def knowledge_status():
    """Chunk counts and last sync timestamp of E3's knowledge RAG index."""
    return KNOWLEDGE_RAG.status()


@app.post("/assistant/knowledge/reindex", tags=["Knowledge"])
def knowledge_reindex(force: bool = False, authorization: Optional[str] = Header(None)):
    """Trigger an incremental (or `force=true` full) re-index of E1's knowledge base. Requires Bearer ADMIN_SERVICE_TOKEN."""
    token = os.getenv("ADMIN_SERVICE_TOKEN", "")
    if not token:
        raise HTTPException(status_code=503, detail={"code": "SERVICE_TOKEN_MISSING",
                                                     "message": "ADMIN_SERVICE_TOKEN n'est pas configuré."})
    if not hmac.compare_digest(authorization or "", f"Bearer {token}"):
        raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED",
                                                     "message": "Jeton de service requis."})
    rag = KnowledgeRAG(ollama_embedder(timeout=120.0)) if KNOWLEDGE_RAG.embedder is not None and LLM.provider != "fake" else KNOWLEDGE_RAG
    return rag.sync(CLIENTS, force=force)

# -------------------------------------------------------------
# Assistant Conversation Endpoints
# -------------------------------------------------------------
DEFAULT_TITLE = "Nouvelle conversation"


def _fold(text: str) -> str:
    """Case- and accent-insensitive form used by conversation search ("QUALITE" finds "qualité")."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(ch)).strip()


def _utc_iso(dt: datetime.datetime) -> str:
    """Stored timestamps are naive UTC: say so, or browsers read them as local time."""
    return dt.replace(tzinfo=datetime.timezone.utc).isoformat()


def _owned_conversation(db: Session, conversation_id: str, user_email: Optional[str],
                        project_id: Optional[str] = None) -> ConversationModel:
    """A conversation is only reachable by its owner (and, when given, inside its project)."""
    q = db.query(ConversationModel).filter(ConversationModel.id == conversation_id,
                                           ConversationModel.user_email == user_email)
    if project_id:
        q = q.filter(ConversationModel.project_id == project_id)
    conv = q.first()
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation introuvable pour cet utilisateur.")
    return conv


def _latest_conversation(db: Session, project_id: str, user_email: Optional[str]) -> Optional[ConversationModel]:
    """The user's most recently active conversation in the project."""
    return db.query(ConversationModel) \
        .outerjoin(MessageModel, MessageModel.conversation_id == ConversationModel.id) \
        .filter(ConversationModel.project_id == project_id, ConversationModel.user_email == user_email) \
        .group_by(ConversationModel.id) \
        .order_by(func.coalesce(func.max(MessageModel.created_at), ConversationModel.created_at).desc()) \
        .first()


def _new_conversation(db: Session, project_id: str, user_email: Optional[str]) -> ConversationModel:
    conv = ConversationModel(id=f"conv_{uuid.uuid4().hex[:8]}", project_id=project_id,
                              user_email=user_email, title=DEFAULT_TITLE)
    db.add(conv)
    db.flush()
    return conv


def _history_entry(m: MessageModel) -> Dict[str, str]:
    """A past message as the model sees it. Assistant answers carry the verified facts they were built on
    (tool evidence: ids and results), so follow-ups ("et avec kruskal ?", "compare les deux p-values")
    keep the earlier columns, datasets and numbers instead of starting over."""
    facts = [f"{e.get('source_id')} : {e.get('summary')}" for e in ((m.metadata_json or {}).get("evidence_refs") or [])[:6]]
    content = m.content if m.role != "assistant" or not facts else \
        m.content + "\n[Faits vérifiés de cette réponse : " + " ; ".join(facts) + "]"
    return {"role": m.role, "content": content}


def _message_to_chat(m: MessageModel) -> ChatMessage:
    meta = m.metadata_json or {}
    return ChatMessage(id=m.id, role=m.role, text=m.content, ts=_utc_iso(m.created_at),
                        evidence_refs=meta.get("evidence_refs"), proposed_actions=meta.get("proposed_actions"),
                        simulated=meta.get("simulated", False))


@app.get("/assistant/messages", response_model=List[ChatMessage], tags=["Assistant"])
def get_messages(project_id: str, user_email: Optional[str] = None, conversation_id: Optional[str] = None,
                 db: Session = Depends(get_db)):
    """Messages of one conversation; without conversation_id, the user's latest conversation in the project."""
    conv = _owned_conversation(db, conversation_id, user_email, project_id) if conversation_id \
        else _latest_conversation(db, project_id, user_email)
    if conv is None:
        return []
    return [_message_to_chat(m) for m in _conversation_messages(db, conv.id)]

def _conversation_messages(db: Session, conv_id: str) -> List[MessageModel]:
    return db.query(MessageModel).filter(MessageModel.conversation_id == conv_id).order_by(MessageModel.created_at).all()


def _summary(conv: ConversationModel, msgs: List[MessageModel]) -> Dict[str, Any]:
    return {"id": conv.id, "project_id": conv.project_id, "user_email": conv.user_email, "title": conv.title,
            "created_at": _utc_iso(conv.created_at), "message_count": len(msgs),
            "last_message": _message_to_chat(msgs[-1]) if msgs else None}


@app.get("/assistant/conversations", response_model=List[ConversationSummary], tags=["Assistant"])
def list_conversations(user_email: str, project_id: Optional[str] = None, q: Optional[str] = None,
                       db: Session = Depends(get_db)):
    """Every saved conversation of one user (optionally one project), most recent activity first.
    `q` keeps those whose title or any message contains it (ignoring case and accents)."""
    query = db.query(ConversationModel).filter(ConversationModel.user_email == user_email)
    if project_id:
        query = query.filter(ConversationModel.project_id == project_id)
    needle = _fold(q or "")
    out = []
    for c in query.all():
        msgs = _conversation_messages(db, c.id)
        if needle and needle not in _fold(c.title) and not any(needle in _fold(m.content) for m in msgs):
            continue
        out.append(_summary(c, msgs))
    out.sort(key=lambda s: s["last_message"].ts if s["last_message"] else s["created_at"], reverse=True)
    return out


@app.get("/assistant/conversations/{conversation_id}", response_model=ConversationDetail, tags=["Assistant"])
def get_conversation(conversation_id: str, user_email: str, db: Session = Depends(get_db)):
    conv = _owned_conversation(db, conversation_id, user_email)
    msgs = _conversation_messages(db, conv.id)
    return {**_summary(conv, msgs), "messages": [_message_to_chat(m) for m in msgs]}


# PUT on the title sub-resource: the API gateway's CORS policy does not allow PATCH.
@app.put("/assistant/conversations/{conversation_id}/title", response_model=ConversationSummary, tags=["Assistant"])
def rename_conversation(conversation_id: str, user_email: str, req: ConversationRename, db: Session = Depends(get_db)):
    conv = _owned_conversation(db, conversation_id, user_email)
    conv.title = req.title
    db.commit()
    return _summary(conv, _conversation_messages(db, conv.id))


@app.delete("/assistant/conversations/{conversation_id}", status_code=204, tags=["Assistant"])
def delete_conversation(conversation_id: str, user_email: str, db: Session = Depends(get_db)):
    conv = _owned_conversation(db, conversation_id, user_email)
    db.query(MessageModel).filter(MessageModel.conversation_id == conv.id).delete()
    db.query(MessageEmbeddingModel).filter(MessageEmbeddingModel.conversation_id == conv.id).delete()  # not retrievable any more
    db.query(ProposalModel).filter(ProposalModel.conversation_id == conv.id).delete()
    db.delete(conv)
    db.commit()


# client_turn_id of the turns the user asked to stop (one worker process: a set is enough)
CANCELLED_TURNS: set = set()


@app.post("/assistant/turns/{client_turn_id}/cancel", status_code=202, tags=["Assistant"])
def cancel_turn(client_turn_id: str):
    """Stop a running assistant turn: generation is interrupted and its messages are not saved."""
    CANCELLED_TURNS.add(client_turn_id)
    return {"client_turn_id": client_turn_id, "status": "cancelling"}


@app.post("/assistant/messages", response_model=ChatMessageResponse, tags=["Assistant"])
def send_message(req: ChatMessageRequest, db: Session = Depends(get_db)):
    # Reads only until the agent has answered: no write transaction stays open during the turn (SQLite would
    # lock the audit/tool-invocation writes) and a cancelled turn leaves nothing behind.
    if req.conversation_id:
        conv = _owned_conversation(db, req.conversation_id, req.user_email, req.project_id)
    else:
        conv = None if req.new_conversation else _latest_conversation(db, req.project_id, req.user_email)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    u_msg = ChatMessage(
        id=f"msg_{uuid.uuid4().hex[:8]}",
        role="user",
        text=req.message,
        ts=now
    )

    state = CONVERSATION_STATE.get(conv.id, {}) if conv else {}
    refs = req.context_refs or []
    ctx = ToolContext(project_id=req.project_id, mode=project_mode(db, req.project_id), clients=CLIENTS,
                      dataset_version_id=next((r for r in refs if r.startswith("dsv_")), state.get("dataset_version_id")),
                      workflow_id=next((r for r in refs if r.startswith("wf_")), state.get("workflow_id")),
                      # the execution on screen (page context only: never carried over to later turns)
                      execution_id=next((r for r in refs if r.startswith("exec_")), None),
                      knowledge_rag=KNOWLEDGE_RAG)
    recent = db.query(MessageModel).filter(MessageModel.conversation_id == conv.id) \
        .order_by(MessageModel.created_at.desc()).limit(HISTORY_MESSAGES).all() if conv else []
    db.rollback()   # end the read transaction before the (long) agent turn
    history = [_history_entry(m) for m in reversed(recent)]
    recall = bool(_RECALL.search(req.message))
    refs = MEMORY.retrieve(req.message, req.project_id, req.user_email, exclude_ids=[m.id for m in recent],
                           conversation_id=None if recall else conv.id) if recall or conv else []
    try:
        turn = AGENT.run(req.message, ctx, history, references=references_block(refs),
                         should_stop=(lambda: req.client_turn_id in CANCELLED_TURNS) if req.client_turn_id else None)
    except LLMUnavailable as e:
        raise HTTPException(status_code=503, detail={"code": e.code, "message": str(e),
                                                     "details": {"provider": LLM.provider, "model": LLM.model}})
    except LLMCancelled as e:   # stopped by the user: nothing is saved, the conversation is unchanged
        raise HTTPException(status_code=409, detail={"code": e.code, "message": str(e), "details": None})
    finally:
        CANCELLED_TURNS.discard(req.client_turn_id)
    actions = []
    if turn.refs.get("workflow_id"):
        actions.append({"kind": "open_workflow", "label": "Ouvrir le workflow dans le Studio", "ref": turn.refs["workflow_id"]})
    a_msg = ChatMessage(
        id=f"msg_{uuid.uuid4().hex[:8]}",
        role="assistant",
        text=turn.answer,
        ts=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        proposed_actions=actions,
        evidence_refs=turn.evidence,
        simulated=False,
    )
    audit.record(req.project_id, "assistant_turn", resource_ref=turn.turn_id, request_id=turn.turn_id,
                 outcome="refused" if turn.refused else ("error" if turn.error else "ok"),
                 reason=json.dumps({"tools": [i["name"] for i in turn.invocations], **turn.usage,
                                    "latency_ms": turn.latency_ms, "grounded": turn.grounded,
                                    "fallback": turn.fallback_used}, ensure_ascii=False))

    conv = db.merge(conv) if conv else _new_conversation(db, req.project_id, req.user_email)
    if conv.title == DEFAULT_TITLE:
        conv.title = req.message.strip()[:60] or DEFAULT_TITLE
    db.add(MessageModel(id=u_msg.id, conversation_id=conv.id, role="user", origin="human", content=u_msg.text))
    db.add(MessageModel(id=a_msg.id, conversation_id=conv.id, role="assistant", origin="ai", content=a_msg.text,
                         metadata_json={"evidence_refs": [r.model_dump() for r in (a_msg.evidence_refs or [])],
                                        "proposed_actions": [a.model_dump() for a in (a_msg.proposed_actions or [])],
                                        "simulated": a_msg.simulated}))
    db.commit()
    CONVERSATION_STATE[conv.id] = {"dataset_version_id": ctx.dataset_version_id, "workflow_id": ctx.workflow_id}
    saved = db.query(MessageModel).filter(MessageModel.id.in_((u_msg.id, a_msg.id))).all()
    MEMORY.index([{"message_id": m.id, "conversation_id": conv.id, "project_id": req.project_id,
                   "user_email": req.user_email, "role": m.role, "text": _history_entry(m)["content"]} for m in saved])

    return ChatMessageResponse(user_message=u_msg, reply=a_msg, conversation_id=conv.id)

# -------------------------------------------------------------
# Goal Parsing & Proposal Endpoints
# -------------------------------------------------------------
GOALS_DB: Dict[str, Dict[str, Any]] = {}


def dataset_version(version_id: str) -> Optional[Dict[str, Any]]:
    """Schéma et projet d'une version de dataset (E1). None si E1 n'est pas configuré ou injoignable."""
    if not E1_SERVICE_URL:
        return None
    try:
        r = httpx.get(f"{E1_SERVICE_URL}/dataset-versions/{version_id}", timeout=2.0)
        if r.status_code == 200:
            return r.json()
    except httpx.HTTPError as e:
        logger.warning(f"E1 dataset lookup failed for {version_id}: {e}")
    return None


@app.post("/assistant/goals/parse", response_model=GoalParseResponse, tags=["Goals"])
def parse_goal(req: GoalParseRequest):
    """Structure un objectif : extraction LLM validée (type, cible, métrique, durée), regex en repli champ par champ."""
    text = req.text or ""
    version = dataset_version(req.dataset_version_id) or {}
    schema = version.get("schema") or []
    g = goal_parser.parse(text, schema, LLM)
    task, mentioned = g["task"], g["target"]
    pt = contracts.pipeline_type(task)
    roles = contracts.guess_roles(schema, task, mentioned) if schema else ({"target": mentioned} if mentioned and task != "clustering" else {})
    target = roles.get("target")
    questions: List[str] = []
    ambiguities: List[str] = []
    needs_target = any(r["role"] == "target" and r["required"] for r in pt["roles"])
    blocking: List[str] = []
    # "Je veux un bon modèle" names no problem type and no column: a question, never a guessed task (clustering…)
    if not contracts.detect_task_from_text(text) and not mentioned:
        ambiguities.append(f"Type de problème non précisé : « {pt['label']} » supposé.")
        blocking.append("Que voulez-vous faire : prédire une colonne (laquelle ?) ou regrouper les lignes en groupes "
                        "similaires (clustering) ?")
    if needs_target and not target:
        ambiguities.append("Cible non identifiée.")
        blocking.append("Quelle colonne faut-il prédire ?")
    elif target and target != mentioned:
        ambiguities.append(f"Cible non précisée : « {target} » supposée.")
        questions.append(f"La cible est-elle bien « {target} » ?")
    questions = blocking + questions
    metric = g["primary_metric"] or pt["default_metric"]
    constraints = [f"Durée maximale d'entraînement : {g['max_minutes']} minutes"] if g["max_minutes"] else []
    goal = GoalSpec(id=f"goal_{uuid.uuid4().hex[:8]}", task=task, target=target,
                    objective=ObjectiveSpec(primary_metric=metric, direction=contracts.metric_direction(metric)),
                    constraints=constraints, ambiguities=ambiguities)
    GOALS_DB[goal.id] = {**goal.model_dump(), "dataset_version_id": req.dataset_version_id, "project_id": version.get("project_id"),
                         "blocking_questions": blocking, "text": text}
    warnings = ["Vérifiez le déséquilibre potentiel des classes avant le split stratifié."] if task == "classification" else []
    return GoalParseResponse(goal=goal, questions=questions, warnings=warnings, simulated=False, parsed_by=g["parser"])


def required_approvals(spec: Dict[str, Any], mode: str, node_types: List[Dict[str, Any]]) -> List[RequiredApproval]:
    """The shared policy's requirements (what E4 will enforce), so Review lists every approval E4 will ask for.
    Expert mode: clicking Run is the (journaled) L2 approval, nothing to ask beforehand."""
    catalog = {t["type"]: t for t in node_types}
    return [RequiredApproval(operation_class=r["operation_class"], node_ids=r["node_ids"], individual=r["individual"])
            for r in policy.requirements(spec, mode, catalog) if r["kind"] != "click"]


def upstream_error(e: ServiceError) -> HTTPException:
    """A refusal from E4 keeps its status; unreachable/unconfigured becomes 503. Never fake data instead."""
    status = e.status if 400 <= e.status < 500 else 503
    return HTTPException(status_code=status, detail={"code": e.code, "message": e.message, "details": e.as_dict()})


@app.post("/assistant/proposals", response_model=PlanProposal, tags=["Proposals"])
def create_proposal(req: PlanProposalRequest, db: Session = Depends(get_db)):
    p_id = f"prop_{uuid.uuid4().hex[:8]}"
    goal = GOALS_DB.get(req.goal_id) or {}
    tuned = ""
    if goal.get("blocking_questions"):   # no workflow without a problem type and, when needed, a target: ask first
        raise HTTPException(status_code=422, detail={
            "code": "GOAL_INCOMPLETE", "details": {"questions": goal["blocking_questions"]},
            "message": "Précisez d'abord votre objectif : " + " ".join(goal["blocking_questions"])})
    task = goal.get("task", "classification")
    pt = contracts.pipeline_type(task)
    project_id = req.project_id or goal.get("project_id")
    body = {"template_id": f"tpl_{task}", "task": task, "origin": "ai", "goal_id": req.goal_id,
            "project_id": project_id,
            "params": {"dataset_version_id": req.dataset_version_id, "target": goal.get("target")},
            "primary_metric": (goal.get("objective") or {}).get("primary_metric"),
            "name": f"Plan IA — {goal.get('target') or pt['label']}"}
    try:
        created = CLIENTS.create_from_template(body)
        wf_id, wfv_id = created["workflow_id"], created["version_id"]
        spec = CLIENTS.workflow_version(wf_id, wfv_id).get("spec") or {}
        tuning, trains = tuning_from_text(goal.get("text") or ""), wb.nodes_of(spec, "train.model")
        if tuning and trains and not wb.nodes_of(spec, "train.tune"):   # "tuning limité à 10 min": built, like the chat
            spec = wb.add_tuning(spec, trains[0]["id"], {"trials": tuning["trials"], "max_minutes": tuning["max_minutes"]})
            tuned = (f"Tuning de {trains[0]['params']['model_id']} : {tuning['trials']} essais, {tuning['max_minutes']} min max"
                     + (f" (plafond de la politique au lieu des {tuning['asked_minutes']} min demandées)"
                        if tuning["asked_minutes"] and tuning["asked_minutes"] > tuning["max_minutes"] else "") + ".")
            wfv_id = CLIENTS.create_version(wf_id, wfv_id, spec, f"IA : {tuned}"[:80])["version_id"]
        node_types = (CLIENTS.node_types() or {}).get("node_types") or []
    except ServiceError as e:
        logger.warning(f"E4 proposal workflow creation failed: {e}")
        raise upstream_error(e)
    prop = PlanProposal(
        id=p_id,
        goal_id=req.goal_id,
        workflow_id=wf_id,
        workflow_version_id=wfv_id,
        rationale={
            "architecture": f"Gabarit {pt['label']} : dataset → split ({pt['default_split']}) → prétraitement adapté → modèles → comparaison → test final.",
            "policy": "Approbations requises selon le mode de gouvernance avant exécution.",
        },
        assumptions=[f"Type de pipeline : {pt['label']}."] + ([f"Cible : « {goal['target']} »."] if goal.get("target") else [])
                    + ([tuned] if tuned else []),
        warnings=[],
        evidence_refs=[
            {"source_type": "rule", "source_id": f"R-TPL-{task}", "summary": f"Gabarit du catalogue partagé pour {pt['label']}"},
            {"source_type": "rule", "source_id": "R-POL-01", "summary": "Matrice de gouvernance appliquée"},
        ],
        required_approvals=required_approvals(spec, project_mode(db, project_id), node_types),
        simulated=False
    )
    db.add(PlanProposalRecord(id=p_id, project_id=project_id, payload_json=prop.model_dump()))
    db.commit()
    return prop


@app.get("/assistant/proposals/{id}", response_model=PlanProposal, tags=["Proposals"])
def get_proposal(id: str, db: Session = Depends(get_db)):
    row = db.get(PlanProposalRecord, id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Proposition introuvable : {id}")
    return PlanProposal(**row.payload_json)


@app.post("/assistant/approvals", status_code=201, tags=["Proposals"])
def approve_from_chat(req: ChatApprovalRequest) -> Dict[str, Any]:
    """The user confirmed an approval card in the chat: recorded in E4 as method "chat_confirm".
    E4 enforces the policy (L3 still requires an explicit click, guided L2 needs node_ids)."""
    body = {"workflow_version_id": req.workflow_version_id, "operation_classes": req.operation_classes,
            "node_ids": req.node_ids, "budget": req.budget, "method": "chat_confirm"}
    try:
        approval = CLIENTS.create_approval({k: v for k, v in body.items() if v is not None})
    except ServiceError as e:
        audit.record(req.project_id, "approval_chat_confirm", actor_type="user", actor_id="u_dev1",
                     resource_ref=req.workflow_version_id, outcome="refused" if e.status < 500 else "error",
                     reason=e.code)
        raise upstream_error(e)
    audit.record(req.project_id, "approval_chat_confirm", actor_type="user", actor_id="u_dev1",
                 resource_ref=req.workflow_version_id, reason=approval.get("id"))
    return approval

# -------------------------------------------------------------
# Explanations & Governance Endpoints
# -------------------------------------------------------------
EXPLAINABLE = {"run": ("le run d'expérience", "get_experiment", "ses métriques et ses paramètres"),
               "execution": ("l'exécution", "get_execution", "son statut, les nœuds en échec, l'erreur et sa cause")}


@app.post("/assistant/explanations", response_model=Explanation, tags=["Assistant"])
def get_explanation(req: ExplanationRequest, db: Session = Depends(get_db)):
    """Explanation written by the agent from the real run/execution (read-only tools, numbers checked)."""
    kind, _, ref = req.subject_ref.partition(":")
    if kind not in EXPLAINABLE or not ref:
        raise HTTPException(status_code=422, detail="subject_ref attendu : run:<id> ou execution:<id>.")
    label, tool, focus = EXPLAINABLE[kind]
    ctx = ToolContext(project_id=req.project_id, mode=project_mode(db, req.project_id), clients=CLIENTS,
                      execution_id=ref if kind == "execution" else None, read_only=True)
    question = (f"Explique {label} {ref}. Appelle d'abord {tool} pour le lire, puis résume en 3 à 5 phrases {focus}, "
                "ce qui explique ce résultat et une piste d'amélioration concrète. N'invente aucun chiffre.")
    try:
        turn = AGENT.run(question, ctx)
    except LLMUnavailable as e:
        raise HTTPException(status_code=503, detail={"code": e.code, "message": str(e),
                                                     "details": {"provider": LLM.provider, "model": LLM.model}})
    audit.record(req.project_id, "assistant_explanation", resource_ref=req.subject_ref, request_id=turn.turn_id,
                 outcome="error" if turn.error else "ok",
                 reason=json.dumps({"tools": [i["name"] for i in turn.invocations], "grounded": turn.grounded,
                                    "fallback": turn.fallback_used, "latency_ms": turn.latency_ms}, ensure_ascii=False))
    return Explanation(subject_ref=req.subject_ref, text=turn.answer, evidence_refs=turn.evidence, simulated=False)

@app.get("/assistant/mode", response_model=ModeResponse, tags=["Policy"])
def get_mode(project_id: str, db: Session = Depends(get_db)):
    mode = project_mode(db, project_id)
    return ModeResponse(project_id=project_id, mode=mode)

@app.put("/assistant/mode", response_model=ModeResponse, tags=["Policy"])
def update_mode(req: ModeUpdateRequest, db: Session = Depends(get_db)):
    row = db.get(ProjectModeModel, req.project_id)
    if row:
        row.mode = req.mode
    else:
        db.add(ProjectModeModel(project_id=req.project_id, mode=req.mode))
    db.commit()
    audit.record(req.project_id, "mode_changed", actor_type="user", actor_id="u_dev1", resource_ref=req.mode)
    return ModeResponse(project_id=req.project_id, mode=req.mode)

@app.get("/assistant/audit", response_model=List[AuditEvent], tags=["Policy"])
def get_audit(project_id: str, action: Optional[str] = None, actor_type: Optional[str] = None,
              request_id: Optional[str] = None, source: Optional[str] = None,
              limit: int = Query(500, ge=1, le=5000)):
    """Persisted decision audit of a project (table audit_events) merged with its Studio approvals and executions
    (read from E4, source=studio), oldest first."""
    rows = [] if source == "studio" else audit.events(project_id, action=action, actor_type=actor_type,
                                                       request_id=request_id, limit=limit)
    if source != "assistant":
        rows += [e for e in audit.studio_events(CLIENTS, project_id)
                 if (not action or e["action"] == action) and (not actor_type or e["actor"]["type"] == actor_type)
                 and (not request_id or e["request_id"] == request_id)]
    return [AuditEvent(**a) for a in sorted(rows, key=lambda a: a["ts"])[-limit:]]

@app.get("/policy/matrix", response_model=PolicyMatrixResponse, tags=["Policy"])
def get_policy_matrix():
    """Served from packages/policy, the single source E4 enforces."""
    # class labels/examples are display text from packages/contracts/policy.json (same file the web reads)
    classes = {c["id"]: c for c in json.loads((CONTRACTS_DIR / "policy.json").read_text(encoding="utf-8"))["classes"]}
    return PolicyMatrixResponse(
        classes=[PolicyClass(**classes[c]) for c in policy.CLASSES],
        modes=list(policy.MODES),
        matrix=[PolicyMatrixRow(cls=c, **policy.MATRIX[c]) for c in policy.CLASSES])


