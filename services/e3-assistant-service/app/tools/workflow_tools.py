"""L1 workflow tools: create and edit DRAFT workflow versions in E4, then run E4's validation.

The LLM picks operations from closed enums (catalog models, steps, ports); `workflow_builder` builds and
locally checks the spec; E4 stores it as a new immutable version (parent = latest) and validates it.
Nothing is executed: no execution endpoint is reachable from these tools.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .. import workflow_builder as wb
from ..contracts import contracts
from ..policy import policy
from .read_tools import ev, resolve_dsv, resolve_workflow, summarize_spec
from .registry import Registry, Tool, ToolContext, ToolResult

SUPERVISED = ("classification", "regression")
_models = sorted({m["id"] for m in contracts.MODELS if set(m["task"]) & set(SUPERVISED) and not m.get("deep_learning")})
_metrics = sorted({m for t in SUPERVISED for m in wb.trainable_metrics(t)})
_steps = sorted({s for t in SUPERVISED for s in contracts.pipeline_type(t)["step_types"]})
_ports = sorted({p["name"] for n in contracts.NODE_TYPES for p in n["input_ports"] + n["output_ports"]})

TaskName = Literal[SUPERVISED]  # type: ignore[valid-type]
ModelId = Literal[tuple(_models)]  # type: ignore[valid-type]
MetricId = Literal[tuple(_metrics)]  # type: ignore[valid-type]
StepType = Literal[tuple(_steps)]  # type: ignore[valid-type]
PortName = Literal[tuple(_ports)]  # type: ignore[valid-type]


class CreateWorkflowArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: TaskName = Field(description="classification (prédire une catégorie) ou regression (prédire un nombre).")
    dataset_version_id: Optional[str] = Field(None, description="Id dsv_… ; par défaut le dataset du contexte.")
    target: Optional[str] = Field(None, description="Nom exact de la colonne à prédire.")
    primary_metric: Optional[MetricId] = None
    models: List[ModelId] = Field(default_factory=list, max_length=3, description="0 à 3 modèles ; vide = modèles par défaut du type.")
    name: Optional[str] = Field(None, max_length=80)


class AddStepArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workflow_id: Optional[str] = Field(None, description="Id wf_… ; par défaut le workflow du contexte.")
    step_type: StepType
    columns: Optional[List[str]] = Field(None, description="Colonnes ; vide = toutes les colonnes compatibles.")
    params: Optional[Dict[str, Any]] = Field(None, description="Paramètres de l'étape (voir list_preprocess_steps), ex. {\"n_components\": 5}.")


class AddModelArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workflow_id: Optional[str] = None
    model_id: ModelId


class ConnectArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workflow_id: Optional[str] = None
    from_node: str = Field(description="Id du nœud source (ex. n2).")
    from_port: PortName
    to_node: str = Field(description="Id du nœud cible (ex. n5).")
    to_port: PortName


class ValidateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workflow_id: Optional[str] = None


def _validation(ctx: ToolContext, wf_id: str, v_id: str) -> Dict[str, Any]:
    rep = ctx.clients.validate(wf_id, v_id)
    issues = [i for layer in rep.get("layers", []) for i in layer.get("issues", [])]
    return {"status": rep.get("status"),
            "layers": {layer["layer"]: layer["status"] for layer in rep.get("layers", [])},
            "errors": [i["message"] for i in issues if i.get("severity") == "error"][:5],
            "warnings": [i["message"] for i in issues if i.get("severity") == "warning"][:3],
            # structure/data/training must be clean; "policy" only says approvals are still needed before running
            "valid": all(layer["status"] != "error" for layer in rep.get("layers", []))}


def _saved(ctx: ToolContext, wf_id: str, v_id: str, parent: Optional[str], spec: Dict[str, Any], change: str,
           name: Optional[str] = None) -> ToolResult:
    val = _validation(ctx, wf_id, v_id)
    s = summarize_spec(spec)
    data = {"workflow_id": wf_id, "version_id": v_id, "parent_version_id": parent, "change": change, "name": name,
            "validation": val, "task": s["task"], "target": s["target"], "objective": s["objective"],
            "n_nodes": s["n_nodes"], "n_edges": s["n_edges"], "nodes": s["nodes"]}
    return ToolResult(data, [ev("rule", v_id, f"{change} — validation E4 : {val['status']}")],
                      {"workflow_id": wf_id, "version_id": v_id})


def _word(name: str, text: str) -> bool:
    """`name` as a standalone word: "churn." ending a sentence counts, "churn.csv" or "churn_e2e" don't."""
    return re.search(rf"(?<![\w.]){re.escape(name)}(?!\w|\.\w)", text or "", re.IGNORECASE) is not None


def _named_columns(schema: List[Dict[str, Any]], text: str, dtypes: List[str]) -> List[str]:
    """Columns the user wrote as a standalone word (not part of a file name like churn.csv)."""
    return [c["name"] for c in schema if c["dtype"] in dtypes and _word(c["name"], text)]


_YES = re.compile(r"^\s*(oui|yes|ok|okay|d'accord|daccord|exact|exactement|c'est ça|c'est bon|vas-y|go|confirm[ée]?)\b", re.IGNORECASE)


_TARGET_WORDS = re.compile(r"cible|target|label|à prédire|a predire|variable à expliquer", re.IGNORECASE)


def _proposed_target(schema: List[Dict[str, Any]], ctx: ToolContext, dtypes: List[str]) -> Optional[str]:
    """The one column the assistant itself put forward as the target in a recent reply ("la colonne churn est la
    seule candidate … pour une cible", or "voulez-vous churn comme cible ?"), newest reply first."""
    for reply in ctx.recent_replies or []:
        if not _TARGET_WORDS.search(reply):
            continue
        # the sentence that talks about the target first, else the whole reply ("… est churn. Comme cible ?")
        for part in [x for x in re.split(r"(?<=[.!?:])\s+|\n+", reply) if _TARGET_WORDS.search(x)] + [reply]:
            named = _named_columns(schema, part, dtypes)
            if len(named) == 1:
                return named[0]
    return None


def _confirmed_target(schema: List[Dict[str, Any]], ctx: ToolContext, dtypes: List[str]) -> Optional[str]:
    """A short yes ("oui", "ok", "vas-y") accepting the target the assistant proposed: the user confirmed it."""
    return _proposed_target(schema, ctx, dtypes) if _YES.match(ctx.user_message or "") else None


def _require_named_target(target: Optional[str], schema: List[Dict[str, Any]], ctx: ToolContext,
                          task: str) -> Optional[str]:
    """Spec §4: an ambiguous target triggers a question. The target must come from the user, not a guess.

    Accepted: a column the user named, or the one the assistant proposed and the user then confirmed ("oui").
    If the model left it empty, that named or confirmed column is used (what the user said, not a guess).
    """
    cols = [c["name"] for c in schema]
    role = next((r for r in contracts.pipeline_type(task)["roles"] if r["role"] == "target"), None)
    dtypes = role["dtypes"] if role else [c["dtype"] for c in schema]
    confirmed = _confirmed_target(schema, ctx, dtypes) if ctx.user_text is not None else None
    if not target and ctx.user_text:
        named = _named_columns(schema, ctx.user_text, dtypes)
        if len(named) == 1:
            return named[0]
        if confirmed:
            return confirmed
    if not target:
        raise wb.BuildError("Cible non précisée par l'utilisateur : pose-lui la question avant de créer le workflow "
                            f"(colonnes possibles : {', '.join(cols)}).")
    if ctx.user_text is not None and target.lower() not in ctx.user_text.lower() and target != confirmed:
        raise wb.BuildError(f"L'utilisateur n'a pas indiqué la cible « {target} » : demande-lui de confirmer la colonne "
                            f"à prédire (colonnes possibles : {', '.join(cols)}).")
    return target


def _user_metric(task: str, ctx: ToolContext) -> Optional[str]:
    """The one metric id the user wrote (latest message first), so the model can't swap f1_macro for f1.
    A metric of the pipeline that training doesn't accept yet is refused rather than silently replaced."""
    for text in (ctx.user_message, ctx.user_text):
        named = {m for m in contracts.pipeline_type(task)["metrics"] if _word(m, text)}
        if len(named) == 1:
            m = named.pop()
            if m not in wb.trainable_metrics(task):
                # shown to the user as is (agent fallback): a plain question, no instruction to the model
                raise wb.BuildError(f"La métrique « {m} » n'est pas encore acceptée pour l'entraînement. Métriques possibles : "
                                    f"{', '.join(wb.trainable_metrics(task))}. Laquelle voulez-vous utiliser ?")
            return m
    return None


# not "tuning": a new goal may ask for one ("tuning limité à 10 min"), create_workflow builds it (user_tuning)
_IMPROVE = re.compile(r"am[ée]liore|optimise|meilleur mod[eè]le|automl", re.IGNORECASE)


_LAUNCH = re.compile(r"\b(lance|lancer|lancez|exécute|exécuter|démarre|démarrer|run)\b", re.IGNORECASE)


_TUNING = re.compile(r"tuning|optimis|hyperparam|réglage", re.IGNORECASE)


def user_tuning(ctx: ToolContext) -> Optional[Dict[str, Any]]:
    """Tuning the user asked for, with their time limit ("tuning limité à 10 min"), within the shared caps; None if not asked."""
    return tuning_from_text(ctx.user_message or ctx.user_text or "")


def tuning_from_text(text: str) -> Optional[Dict[str, Any]]:
    """Same, from any text (the goal form's sentence included)."""
    if not _TUNING.search(text):
        return None
    m = re.search(r"(\d+)\s*min", text, re.IGNORECASE)
    asked = int(m.group(1)) if m else None
    minutes = min(asked or policy.AUTO_TUNE_BUDGET["max_minutes"], policy.BUDGET_CAPS["max_minutes"])
    return {"trials": policy.AUTO_TUNE_BUDGET["trials"], "max_minutes": minutes, "asked_minutes": asked}


def create_workflow(a: CreateWorkflowArgs, ctx: ToolContext, with_register: bool = True,
                    confirmed_target: bool = False) -> ToolResult:
    if with_register and ctx.mode == "auto" and _IMPROVE.search(ctx.user_message or ""):
        raise wb.BuildError("Mode Auto : pour améliorer le meilleur modèle, appelle propose_auto_plan (il reprend la cible, "
                            "le dataset et la métrique du workflow existant et garde le meilleur modèle) au lieu de create_workflow.")
    if ctx.mode == "auto" and _LAUNCH.search(ctx.user_message or ""):   # live: « le plan » was read as the column plan
        raise wb.BuildError("L'utilisateur demande de lancer une exécution, pas un nouveau workflow : appelle "
                            "request_execution (sans identifiant, elle lance la version approuvée pas encore exécutée).")
    v = resolve_dsv(a.dataset_version_id, ctx)
    target = a.target if confirmed_target else _require_named_target(a.target, v.get("schema") or [], ctx, a.task)
    a = a.model_copy(update={"target": target,
                             "primary_metric": _user_metric(a.task, ctx) or a.primary_metric})
    available = {m["id"] for m in ctx.clients.model_catalog(a.task) if not m.get("disabled")}
    blocked = [m for m in a.models if m not in available]
    if blocked:
        raise wb.BuildError(f"Modèle(s) indisponible(s) dans le catalogue E2 : {', '.join(blocked)}.")
    spec = wb.build_workflow(a.task, v["id"], v.get("schema") or [], a.target, a.primary_metric, list(a.models),
                            with_register=with_register)
    tuning, tuning_text = user_tuning(ctx) if with_register else None, ""
    if tuning:   # asked in the same sentence: built now, never dropped silently
        first = wb.nodes_of(spec, "train.model")[0]
        spec = wb.add_tuning(spec, first["id"], {"trials": tuning["trials"], "max_minutes": tuning["max_minutes"]})
        capped = tuning["asked_minutes"] and tuning["asked_minutes"] > tuning["max_minutes"]
        tuning_text = (f", tuning de {first['params']['model_id']} ({tuning['trials']} essais, {tuning['max_minutes']} min max"
                       + (f", plafond de la politique au lieu des {tuning['asked_minutes']} min demandées" if capped else "") + ")")
    target = spec["metadata"].get("target")
    name = a.name or f"Plan IA — {target or a.task} ({v.get('name')})"
    r = ctx.clients.create_workflow(ctx.project_id, name, spec)
    models = [n["params"]["model_id"] for n in wb.nodes_of(spec, "train.model")]
    return _saved(ctx, r["workflow_id"], r["version_id"], None, spec,
                  f"Workflow {a.task} créé : cible {target}, métrique {spec['metadata']['objective']['primary_metric']}, "
                  f"modèles {', '.join(models)}{tuning_text}" + (", puis test final et enregistrement (à approuver)" if with_register else ""), name)


def _edit(ctx: ToolContext, wf_id: Optional[str], op) -> ToolResult:
    cur = resolve_workflow(wf_id, ctx)
    wf, ver = cur["workflow"], cur["version"]
    spec, change = op(ver["spec"])
    r = ctx.clients.create_version(wf["id"], ver["id"], spec, f"IA : {change}"[:80])
    return _saved(ctx, wf["id"], r["version_id"], ver["id"], spec, change, wf.get("name"))


def _schema_of(spec: Dict[str, Any], ctx: ToolContext) -> List[Dict[str, Any]]:
    ds = wb.nodes_of(spec, "data.dataset")
    dsv = ds[0]["params"].get("dataset_version_id") if ds else None
    return resolve_dsv(dsv, ctx).get("schema") or []


def add_preprocessing_step(a: AddStepArgs, ctx: ToolContext) -> ToolResult:
    return _edit(ctx, a.workflow_id, lambda spec: wb.add_preprocessing_step(spec, _schema_of(spec, ctx), a.step_type, a.columns, a.params))


def add_training_model(a: AddModelArgs, ctx: ToolContext) -> ToolResult:
    def op(spec):
        if a.model_id not in {m["id"] for m in ctx.clients.model_catalog(wb.task_of(spec)) if not m.get("disabled")}:
            raise wb.BuildError(f"« {a.model_id} » n'est pas disponible dans le catalogue E2 pour {wb.task_of(spec)}.")
        return wb.add_training_model(spec, a.model_id)
    return _edit(ctx, a.workflow_id, op)


def connect_nodes(a: ConnectArgs, ctx: ToolContext) -> ToolResult:
    return _edit(ctx, a.workflow_id, lambda spec: wb.connect_nodes(spec, a.from_node, a.from_port, a.to_node, a.to_port))


def validate_workflow(a: ValidateArgs, ctx: ToolContext) -> ToolResult:
    cur = resolve_workflow(a.workflow_id, ctx)
    wf, ver = cur["workflow"], cur["version"]
    val = _validation(ctx, wf["id"], ver["id"])
    return ToolResult({"workflow_id": wf["id"], "version_id": ver["id"], "validation": val},
                      [ev("rule", ver["id"], f"Validation E4 de « {wf.get('name')} » : {val['status']}")],
                      {"workflow_id": wf["id"], "version_id": ver["id"]})


def register_workflow_tools(reg: Registry) -> None:
    add = lambda *a, **k: reg.add(Tool(*a, **k))  # noqa: E731
    add("create_workflow", "Crée un BROUILLON de workflow (dataset → split → prétraitement → modèles → comparaison) dans E4 et le valide. N'exécute rien.",
        CreateWorkflowArgs, "L1", "E4", create_workflow, mutates=True)
    add("add_preprocessing_step", "Ajoute une étape de prétraitement au workflow (nouvelle version validée).",
        AddStepArgs, "L1", "E4", add_preprocessing_step, mutates=True)
    add("add_training_model", "Ajoute un nœud d'entraînement d'un modèle du catalogue (nouvelle version validée). N'entraîne rien.",
        AddModelArgs, "L1", "E4", add_training_model, mutates=True)
    add("connect_nodes", "Relie une sortie d'un nœud à une entrée compatible d'un autre (nouvelle version validée).",
        ConnectArgs, "L1", "E4", connect_nodes, mutates=True)
    add("validate_workflow", "Relance la validation E4 (4 couches) de la dernière version d'un workflow.",
        ValidateArgs, "L1", "E4", validate_workflow)
