"""Tools over the shared admin catalog (admin-service): read declarations, run a declared statistical test (E1),
create a component (tested in the sandbox first) or a model declaration and put it in a draft workflow.

Writes to the shared catalog happen only when the user's messages explicitly ask to create something; every
write is audited by the dispatcher (mutates=True). A component whose sandbox test fails is deleted again.
"""
from __future__ import annotations

import ast
import re
import unicodedata
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from .. import admin_catalog
from .. import workflow_builder as wb
from ..clients import ServiceError
from ..contracts import contracts
from .read_tools import ev, resolve_dsv
from .registry import Registry, Tool, ToolContext, ToolDenied, ToolResult
from .workflow_tools import _edit

Kind = Literal["tests", "models", "metrics", "components", "llm-providers"]
SLUG = r"^[a-z][a-z0-9_]{1,39}$"
NAME = r"^[a-z][a-z0-9_]{0,39}$"
PortType = Literal[tuple(sorted({p["type"] for n in contracts.NODE_TYPES for p in n["input_ports"] + n["output_ports"]}))]  # type: ignore[valid-type]
Task = Literal[tuple(contracts.TASKS)]  # type: ignore[valid-type]
BY_ASSISTANT = "Créé par l'assistant IA."
MAX_CODE_SHOWN = 4000


# ------------------------------------------------------------------ args
class ListArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Optional[Kind] = Field(None, description="Type de déclaration ; vide = tous.")


class GetArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Kind
    id: str


class StatTestArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    test_id: str = Field(description="anova, kruskal, ttest, mannwhitney, chi2, pearson, spearman, shapiro ou ks "
                                     "(exécutables SANS déclaration), ou l'id d'un test déclaré dans l'admin.")
    dataset_version_id: Optional[str] = None
    value: Optional[str] = Field(None, description="Colonne numérique testée (tests entre groupes, normalité).")
    group: Optional[str] = Field(None, description="Colonne catégorielle définissant les groupes.")
    x: Optional[str] = Field(None, description="1re colonne (chi2, pearson, spearman).")
    y: Optional[str] = Field(None, description="2e colonne (chi2, pearson, spearman).")


class Port(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=NAME)
    type: PortType
    multiple: bool = False


class Param(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=NAME)
    type: Literal["integer", "number", "string", "boolean"]
    title: Optional[str] = None
    default: Optional[Union[bool, int, float, str]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: Optional[List[Union[int, float, str]]] = None


class CreateComponentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=SLUG, description="Identifiant snake_case (le nœud sera custom.<id>).")
    label: str = Field(min_length=1, max_length=80)
    description: Optional[str] = Field(None, max_length=800)
    input_ports: List[Port] = Field(default_factory=list, max_length=8)
    output_ports: List[Port] = Field(min_length=1, max_length=8)
    params: List[Param] = Field(default_factory=list, max_length=30)
    code: str = Field(min_length=1, max_length=20000,
                      description="Python (numpy, pandas) définissant run(inputs, params) -> {port_de_sortie: valeur}. "
                                  "inputs[port] est une LISTE de références (chaînes, ex. ['dsv_…']) ; pas de réseau ni de fichiers. "
                                  "Ex. : def run(inputs, params):\n    return {'out': (inputs.get('dataset') or [''])[0]}")
    test_inputs: Dict[str, Any] = Field(default_factory=dict, description="Entrées d'exemple ; vide = une référence factice par port d'entrée.")
    test_params: Dict[str, Any] = Field(default_factory=dict)
    workflow_id: Optional[str] = Field(None, description="Workflow (id wf_… ou nom) où ajouter le nœud après un test réussi ; "
                                                         "vide = workflow courant s'il existe, sinon aucun.")
    node_params: Dict[str, Any] = Field(default_factory=dict, description="Paramètres du nœud ajouté au workflow.")


class AddNodeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workflow_id: Optional[str] = None
    component_id: str = Field(description="Id du composant (avec ou sans le préfixe custom.).")
    params: Dict[str, Any] = Field(default_factory=dict)
    inputs: Dict[str, str] = Field(default_factory=dict, description="Optionnel : {port_d_entrée: \"n3.port_de_sortie\"} ; "
                                                                     "par défaut, dernier nœud produisant le bon type.")


class CreateModelArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=SLUG)
    label: str = Field(min_length=1, max_length=120)
    task: List[Task] = Field(min_length=1)
    family: str = Field("Personnalisé", max_length=60)
    hyperparameters: List[Param] = Field(default_factory=list, max_length=40)
    dependencies: List[str] = Field(default_factory=list, max_length=20, description="Paquets pip, ex. xgboost>=2.0.")
    workflow_id: Optional[str] = Field(None, description="Workflow où ajouter un nœud d'entraînement ; vide = workflow courant s'il existe.")


# ------------------------------------------------------------------ helpers
def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c)).lower()


_CREATE = re.compile(r"\b(cree|creer|creez|creation|ajoute|ajouter|ajoutez|declare|declarer|enregistre|"
                     r"create|add|declare|register|new|nouveau|nouvelle|fabrique|construis|implemente)\b")


def _require_explicit(ctx: ToolContext, what: str, words: List[str]) -> None:
    """A shared-catalog write needs a user message asking to create this kind of thing."""
    if ctx.user_text is None:
        return
    t = _fold(ctx.user_text)
    if not (_CREATE.search(t) and any(w in t for w in words)):
        raise ToolDenied(f"Créer un {what} dans le catalogue partagé demande une demande explicite de l'utilisateur : "
                         f"propose-le et attends sa confirmation.")


def _strip_custom(cid: str) -> str:
    return cid[len("custom."):] if cid.startswith("custom.") else cid


def _summary(kind: str, d: Dict[str, Any]) -> Dict[str, Any]:
    if kind == "components":
        return {"id": _strip_custom(d.get("type", "")), "node_type": d.get("type"), "label": d.get("label"),
                "description": d.get("description"), "inputs": [f"{p['name']}:{p['type']}" for p in d.get("input_ports") or []],
                "outputs": [f"{p['name']}:{p['type']}" for p in d.get("output_ports") or []],
                "params": list(((d.get("params_schema") or {}).get("properties") or {}))}
    if kind == "models":
        return {"id": d.get("id"), "label": d.get("label"), "task": d.get("task"), "family": d.get("family"),
                "hyperparameters": list(((d.get("params_schema") or {}).get("properties") or {})),
                "dependencies": d.get("dependencies") or [], "trainable_by_e2": False}
    if kind == "tests":
        return {k: d.get(k) for k in ("id", "name", "category", "formula", "description") if d.get(k)}
    if kind == "metrics":
        return {k: d.get(k) for k in ("id", "label", "task", "direction") if d.get(k)}
    return {k: d.get(k) for k in ("id", "name", "kind", "model", "has_api_key") if k in d}


def _key(kind: str) -> str:
    return {"llm-providers": "llm_providers"}.get(kind, kind)


# ------------------------------------------------------------------ handlers
def list_admin_declarations(a: ListArgs, ctx: ToolContext) -> ToolResult:
    cat = admin_catalog.sync(ctx.clients, force=True)
    kinds = [a.kind] if a.kind else ["tests", "models", "metrics", "components", "llm-providers"]
    data = {k: [_summary(k, d) for d in cat.get(_key(k)) or []] for k in kinds}
    if "tests" in kinds:
        data["built_in_tests_runnable_without_declaration"] = BUILT_IN_TESTS
    counts = ", ".join(f"{k} {len(data[k])}" for k in kinds)
    return ToolResult({"declarations": data}, [ev("rule", "admin:catalog", f"Catalogue admin : {counts}")])


def get_admin_declaration(a: GetArgs, ctx: ToolContext) -> ToolResult:
    admin_catalog.sync(ctx.clients, force=True)
    d = admin_catalog.find(a.kind, a.id)
    if not d:
        raise ServiceError("ADMIN", 404, "NOT_FOUND", f"Aucune déclaration {a.kind} « {a.id} » dans le catalogue admin.")
    data = _summary(a.kind, d)
    if a.kind == "components":
        code = d.get("code") or ""
        data["code"] = code[:MAX_CODE_SHOWN] + ("\n# … (tronqué)" if len(code) > MAX_CODE_SHOWN else "")
    if a.kind == "models":
        data["params_schema"] = d.get("params_schema")
    return ToolResult(data, [ev("rule", f"admin:{a.kind}:{a.id}", f"Déclaration {a.kind} « {data.get('label') or data.get('name') or a.id} »")])


BUILT_IN_TESTS = ["anova", "kruskal", "ttest", "mannwhitney", "chi2", "pearson", "spearman", "shapiro", "ks"]
NUMERIC = ("int", "float")


def _builtin(test_id: str) -> str:
    """A made-up id such as anova_tenure_months → anova (E1 also recognises aliases like khi_deux)."""
    t = _fold(test_id)
    return next((k for k in BUILT_IN_TESTS if t == k or t.startswith(k + "_") or t.startswith(k + "-")), test_id)


def _columns_from_text(schema: List[Dict[str, Any]], text: str) -> List[Dict[str, Any]]:
    """Columns the user named, in the order they appear in the message."""
    found = []
    for c in schema:
        m = re.search(rf"(?<![\w.]){re.escape(c['name'])}(?![\w.])", text or "", re.IGNORECASE)
        if m:
            found.append((m.start(), c))
    return [c for _, c in sorted(found, key=lambda x: x[0])]


def run_statistical_test(a: StatTestArgs, ctx: ToolContext) -> ToolResult:
    v = resolve_dsv(a.dataset_version_id, ctx)
    declared = admin_catalog.find("tests", a.test_id) if admin_catalog.sync(ctx.clients) else None
    test_id = a.test_id if declared else _builtin(a.test_id)
    body = {k: getattr(a, k) for k in ("value", "group", "x", "y") if getattr(a, k)}
    if not body and ctx.user_text:   # the model forgot the columns: use the latest user message that names some
        schema = v.get("schema") or []
        named = next((n for line in reversed(ctx.user_text.splitlines()) if (n := _columns_from_text(schema, line))), [])
        num = [c["name"] for c in named if c["dtype"] in NUMERIC]
        cat = [c["name"] for c in named if c["dtype"] not in NUMERIC]
        if num:
            body["value"] = num[0]
        if cat:
            body["group"] = cat[0]
        if len(named) >= 2:
            body["x"], body["y"] = named[0]["name"], named[1]["name"]
    if declared:
        body["test_name"] = declared.get("name")
    r = ctx.clients.run_stat_test(v["id"], test_id, body)
    keep = ("test", "label", "h0", "columns", "n", "statistic", "p_value", "alpha", "reject_h0", "decision", "details", "on_sample")
    data = {k: r.get(k) for k in keep if k in r}
    data["declared_test"] = {"id": declared["id"], "name": declared.get("name"), "formula": declared.get("formula")} if declared else None
    return ToolResult(data, [ev("dataset", v["id"], f"{r.get('label')} : statistique {r.get('statistic')}, p = {r.get('p_value')} (n = {r.get('n')})")])


TEMPLATE = ("def run(inputs, params):\n    ref = (inputs.get('dataset') or [''])[0]\n"
            "    return {'out': f\"{params.get('label', 'x')} : {ref}\"}")


def _check_code(a: CreateComponentArgs) -> None:
    try:
        tree = ast.parse(a.code)
    except SyntaxError as e:
        raise wb.BuildError(f"Code Python invalide (ligne {e.lineno}) : {e.msg}.") from e
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"), None)
    if fn is None or [x.arg for x in fn.args.args] != ["inputs", "params"]:
        raise wb.BuildError("Le code doit définir au premier niveau `def run(inputs, params):` qui renvoie un dict "
                            f"{{port_de_sortie: valeur}} pour les ports {', '.join(p.name for p in a.output_ports)}. Exemple :\n{TEMPLATE}")


def _admin_write(kind: str, doc: Dict[str, Any], ctx: ToolContext) -> None:
    try:
        ctx.clients.admin_create(kind, doc)
    except ServiceError as e:
        if e.status in (409, 422):
            errs = (e.details or {}).get("errors") if isinstance(e.details, dict) else None
            raise wb.BuildError(f"Déclaration refusée par l'admin : {e.message} {errs or ''}".strip()) from e
        raise


def _workflow_id(ref: Optional[str], ctx: ToolContext) -> Optional[str]:
    """Accepts an id (wf_…) or a workflow name; checked BEFORE anything is written."""
    if not ref:
        return ctx.workflow_id
    wfs = ctx.clients.list_workflows(ctx.project_id)
    for w in wfs:
        if ref in (w.get("id"), w.get("workflow_id")) or _fold(w.get("name", "")) == _fold(ref):
            return w.get("id") or w.get("workflow_id")
    raise wb.BuildError(f"Workflow « {ref} » introuvable (workflows : "
                        + ", ".join(f"{w.get('name')} = {w.get('id') or w.get('workflow_id')}" for w in wfs) + ").")


def _add_node(ctx: ToolContext, wf_id: str, t: str, params: Dict[str, Any]) -> ToolResult:
    return _edit(ctx, wf_id, lambda spec: wb.add_custom_node(spec, t, params, None))


def create_component(a: CreateComponentArgs, ctx: ToolContext) -> ToolResult:
    _require_explicit(ctx, "composant", ["composant", "component", "noeud", "node", "bloc"])
    wf_id = _workflow_id(a.workflow_id, ctx)
    admin_catalog.sync(ctx.clients, force=True)
    if admin_catalog.find("components", a.id):   # already declared (e.g. a retry): reuse it, never overwrite
        data: Dict[str, Any] = {"component_id": a.id, "node_type": f"custom.{a.id}", "created": False,
                                "note": "Composant déjà déclaré : réutilisé tel quel.", "added_to_workflow": None}
        refs = {"component_id": a.id}
        evidence = [ev("rule", f"custom.{a.id}", f"Composant « {a.id} » déjà dans le catalogue admin")]
        if wf_id:
            res = _add_node(ctx, wf_id, f"custom.{a.id}", a.node_params)
            data["added_to_workflow"] = {k: res.data.get(k) for k in ("workflow_id", "version_id", "change", "validation")}
            evidence += res.evidence
            refs.update(res.refs)
        return ToolResult(data, evidence, refs)
    _check_code(a)
    doc = a.model_dump(exclude={"test_inputs", "test_params"}, exclude_none=True)
    doc["description"] = f"{a.description or a.label} — {BY_ASSISTANT}"
    _admin_write("components", doc, ctx)
    inputs = a.test_inputs or {p.name: [f"{p.type.lower()}_exemple"] for p in a.input_ports}
    params = {**{p.name: p.default for p in a.params if p.default is not None}, **a.test_params}
    try:
        test = ctx.clients.admin_test_component(a.id, inputs, params)
    except ServiceError:
        ctx.clients.admin_delete("components", a.id)
        raise
    if test.get("status") != "succeeded":
        ctx.clients.admin_delete("components", a.id)
        raise wb.BuildError(f"Le test du composant dans le bac à sable a échoué ({test.get('status')}) : {test.get('error')}. "
                            "Le composant a été supprimé ; corrige le code et réessaie.")
    admin_catalog.sync(ctx.clients, force=True)
    outputs = {k: (str(v)[:200]) for k, v in (test.get("outputs") or {}).items()}
    data = {"component_id": a.id, "node_type": f"custom.{a.id}", "created": True, "test_status": test.get("status"),
                            "test_outputs": outputs, "duration_ms": test.get("duration_ms"), "added_to_workflow": None}
    evidence = [ev("rule", f"custom.{a.id}", f"Composant « {a.label} » créé et testé dans le bac à sable ({test.get('duration_ms')} ms)")]
    refs = {"component_id": a.id}
    if wf_id:
        res = _add_node(ctx, wf_id, f"custom.{a.id}", a.node_params)
        data["added_to_workflow"] = {k: res.data.get(k) for k in ("workflow_id", "version_id", "change", "validation")}
        evidence += res.evidence
        refs.update(res.refs)
    else:
        data["note"] = "Composant non ajouté à un workflow : appelle add_custom_node avec le workflow_id pour l'ajouter."
    return ToolResult(data, evidence, refs)


def add_custom_node(a: AddNodeArgs, ctx: ToolContext) -> ToolResult:
    admin_catalog.sync(ctx.clients, force=True)
    t = f"custom.{_strip_custom(a.component_id)}"
    if t not in contracts.NODE_TYPE_BY_ID:
        known = [x for x in contracts.NODE_TYPE_BY_ID if x.startswith("custom.")]
        raise wb.BuildError(f"Composant « {t} » absent du catalogue admin (composants : {', '.join(known) or 'aucun'}).")
    return _edit(ctx, _workflow_id(a.workflow_id, ctx), lambda spec: wb.add_custom_node(spec, t, a.params, a.inputs))


def create_model(a: CreateModelArgs, ctx: ToolContext) -> ToolResult:
    admin_catalog.sync(ctx.clients, force=True)
    if a.id in contracts.MODEL_BY_ID and not admin_catalog.is_custom_model(a.id):
        raise wb.BuildError(f"« {a.id} » est déjà un modèle du catalogue de base : utilise add_training_model.")
    created = False
    if not admin_catalog.is_custom_model(a.id):
        _require_explicit(ctx, "modèle", ["modele", "model", "algorithme", "algorithm"])
        doc = a.model_dump(exclude={"workflow_id"}, exclude_none=True)
        _admin_write("models", doc, ctx)
        admin_catalog.sync(ctx.clients, force=True)
        created = True
    data: Dict[str, Any] = {"model_id": a.id, "created": created, "dependencies": a.dependencies, "trainable_by_e2": False,
                            "note": "E2 n'entraîne que les modèles codés dans son moteur : ce nœud sera refusé à l'exécution "
                                    "tant qu'E2 ne prend pas en charge ce modèle. Les dépendances ne sont pas installées "
                                    "automatiquement : un administrateur doit les ajouter à l'image E2."}
    evidence = [ev("rule", f"admin:models:{a.id}", f"Modèle « {a.label} » {'déclaré' if created else 'déjà déclaré'} dans le catalogue admin")]
    refs: Dict[str, str] = {"model_id": a.id}
    if a.workflow_id or ctx.workflow_id:
        res = _edit(ctx, a.workflow_id, lambda spec: wb.add_training_model(spec, a.id))
        data["workflow"] = {k: res.data.get(k) for k in ("workflow_id", "version_id", "change", "validation")}
        evidence += res.evidence
        refs.update(res.refs)
    return ToolResult(data, evidence, refs)


def register_admin_tools(reg: Registry) -> None:
    add = lambda *a, **k: reg.add(Tool(*a, **k))  # noqa: E731
    add("list_admin_declarations", "Liste le catalogue d'administration partagé : tests statistiques, modèles, métriques, "
        "composants (nœuds custom.*) et fournisseurs LLM déclarés.", ListArgs, "L0", "ADMIN", list_admin_declarations)
    add("get_admin_declaration", "Détail d'une déclaration admin (code d'un composant, hyperparamètres d'un modèle, formule d'un test).",
        GetArgs, "L0", "ADMIN", get_admin_declaration)
    add("run_statistical_test", "Exécute un test statistique (déclaré dans l'admin ou anova, kruskal, ttest, mannwhitney, chi2, "
        "pearson, spearman, shapiro, ks) sur toutes les lignes d'un dataset dans E1 ; renvoie statistique, p-value et décision à 5 %.",
        StatTestArgs, "L0", "E1", run_statistical_test)
    add("create_component", "Crée un composant (nœud custom.<id>) dans le catalogue admin, le teste dans le bac à sable "
        "et le supprime si le test échoue ; avec workflow_id, l'ajoute aussi au workflow. Uniquement si l'utilisateur le demande.",
        CreateComponentArgs, "L1", "ADMIN", create_component, mutates=True)
    add("add_custom_node", "Ajoute un composant du catalogue admin (custom.*) au brouillon de workflow et relie ses entrées.",
        AddNodeArgs, "L1", "E4", add_custom_node, mutates=True)
    add("create_model", "Déclare un modèle personnalisé dans le catalogue admin (si absent) et ajoute son nœud d'entraînement "
        "au workflow. N'installe aucune dépendance et n'entraîne rien. Uniquement si l'utilisateur le demande explicitement.",
        CreateModelArgs, "L1", "ADMIN", create_model, mutates=True)
