"""Auto mode (WP09): bounded AutoML proposed by the assistant, executed only by E4 (rule D2).

1. propose_auto_plan      : draft version with a portfolio of AUTO_PORTFOLIO_SIZE models → eval.compare, plus the
                            plan budget the user approves once (Auto mode: L2 plan approval, lineage scope).
2. request_execution      : asks E4 to run a version. Only in Auto mode and within AUTO_RUN_CAPS; E4 re-checks every
                            approval and answers 403 APPROVAL_REQUIRED when the user still has to approve.
3. derive_tuning_version  : after a finished run, reads eval.compare's `best`, adds train.tune for that model
                            (AUTO_TUNE_BUDGET) in a derived version that reuses the finished execution.
The budgets and caps live in packages/policy; final test and registration (L3) are never added here.
"""
from __future__ import annotations

import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from .. import audit
from .. import workflow_builder as wb
from ..clients import ServiceError
from ..contracts import contracts
from ..policy import policy
from .read_tools import ev, pick_best, resolve_dsv, resolve_workflow, run_view
from .registry import Registry, Tool, ToolContext, ToolDenied, ToolResult
from .workflow_tools import CreateWorkflowArgs, MetricId, TaskName, _saved, create_workflow, user_tuning

RUN_ACTION = "execution_requested"


def plan_budget(n_models: int) -> Dict[str, int]:
    """Budget of the whole Auto lineage: the portfolio plus one tuned model, within the shared caps."""
    t = policy.AUTO_TUNE_BUDGET
    return {"trials": t["trials"], "max_minutes": t["max_minutes"], "models": min(n_models + 1, policy.BUDGET_CAPS["models"])}


# ------------------------------------------------------------------ 1. portfolio
class AutoPlanArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: TaskName
    dataset_version_id: Optional[str] = Field(None, description="Id dsv_… ; par défaut le dataset du contexte.")
    target: Optional[str] = Field(None, description="Nom exact de la colonne à prédire.")
    primary_metric: Optional[MetricId] = None


def portfolio(task: str, available: List[Dict[str, Any]]) -> List[str]:
    """Template models first, then the rest of the catalog; never deep learning (heavy) in a bounded plan."""
    ok = [m["id"] for m in available if not m.get("disabled") and not m.get("deep_learning") and task in m.get("task", [task])]
    order = list(contracts.pipeline_type(task)["template"]["models"]) + ok
    return [m for m in dict.fromkeys(order) if m in ok][:policy.AUTO_PORTFOLIO_SIZE]


def scoped_runs(ctx: ToolContext) -> List[Dict[str, Any]]:
    """The runs "my model" refers to, so scores of different tasks or datasets are never compared: the run(s) the user
    names, else the workflow on screen, else the latest run's split (same dataset and protocol); then only the runs
    scored on that group's primary metric."""
    runs = [r for r in ctx.clients.experiments(ctx.project_id) if r.get("project_id") == ctx.project_id]
    if not runs:
        return []
    text = ctx.user_text or ""
    named = [r for r in runs if r["id"] in text]
    if named:
        return named
    wf_id = ctx.workflow_id
    if ctx.execution_id:
        try:
            wf_id = ctx.clients.execution(ctx.execution_id).get("workflow_id") or wf_id
        except Exception:   # noqa: BLE001 - fall back to the latest split
            pass
    scope: List[Dict[str, Any]] = []
    if wf_id:
        try:
            execs = {x["id"] for x in ctx.clients.list_executions(wf_id)}
            scope = [r for r in runs if r.get("execution_id") in execs]
        except Exception:   # noqa: BLE001
            scope = []
    if not scope:
        latest = max(runs, key=lambda r: r.get("created_at") or "")
        scope = [r for r in runs if r.get("split_id") == latest.get("split_id")]
    metric = max(scope, key=lambda r: r.get("created_at") or "").get("primary_metric")
    return [r for r in scope if r.get("primary_metric") == metric]


def best_run(ctx: ToolContext) -> Optional[Dict[str, Any]]:
    """The best run among those "my model" refers to (test scores first, then the primary metric in its direction)."""
    return pick_best(scoped_runs(ctx))


def _inherited(ctx: ToolContext, run: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Target, dataset, task and metric of the workflow that trained `run` (else the project's latest workflow with a
    target): the user already confirmed them when that workflow was built, so "improve the best model" needs no re-ask."""
    wf_ids: List[str] = []
    if run and run.get("execution_id"):
        try:
            wf_ids.append(ctx.clients.execution(run["execution_id"])["workflow_id"])
        except Exception:   # noqa: BLE001 - fall back to the project's workflows
            pass
    wf_ids += [w["id"] for w in sorted(ctx.clients.list_workflows(ctx.project_id), key=lambda w: w.get("created_at") or "", reverse=True)]
    for wf_id in dict.fromkeys(wf_ids):
        try:
            spec = resolve_workflow(wf_id, ctx)["version"].get("spec") or {}
        except Exception:   # noqa: BLE001
            continue
        meta = spec.get("metadata") or {}
        ds = wb.nodes_of(spec, "data.dataset")
        if meta.get("target") and ds:
            return {"target": meta["target"], "task": meta.get("task"), "dataset_version_id": ds[0]["params"].get("dataset_version_id"),
                    "primary_metric": (meta.get("objective") or {}).get("primary_metric"), "workflow_id": wf_id}
    return {}


def propose_auto_plan(a: AutoPlanArgs, ctx: ToolContext) -> ToolResult:
    run = best_run(ctx)
    inh = _inherited(ctx, run)
    dsv = a.dataset_version_id or inh.get("dataset_version_id")
    cols = {c["name"] for c in resolve_dsv(dsv, ctx).get("schema") or []}
    given = a.target if a.target in cols or not cols else None   # "f1_macro" is a metric, not a choice of target
    # the user confirmed the inherited target when their workflow was built; another column must still be asked
    confirmed = bool(inh.get("target")) and dsv == inh.get("dataset_version_id") and given in (None, inh["target"])
    task = inh.get("task") or a.task if confirmed else a.task
    models = portfolio(task, ctx.clients.model_catalog(task))
    if run and run.get("model_id") in {m["id"] for m in ctx.clients.model_catalog(task) if not m.get("disabled")}:
        models = list(dict.fromkeys([run["model_id"], *models]))[:policy.AUTO_PORTFOLIO_SIZE]   # the best model stays in
    if len(models) < 2:
        raise wb.BuildError(f"Pas assez de modèles disponibles pour un portefeuille ({', '.join(models) or 'aucun'}).")
    target = given or inh.get("target")
    res = create_workflow(CreateWorkflowArgs(task=task, dataset_version_id=dsv,
                                             target=target, primary_metric=(inh.get("primary_metric") or a.primary_metric) if confirmed
                                             else a.primary_metric or inh.get("primary_metric"),
                                             models=models), ctx, with_register=False,
                          confirmed_target=confirmed)
    if run:
        res.data["best_run"] = run_view(run)
    budget = plan_budget(len(models))
    asked = user_tuning(ctx)
    if asked:   # "tuning limité à 10 min": the plan's tuning step and budget take the user's limit
        budget["max_minutes"] = asked["max_minutes"]
    res.data["auto_plan"] = {
        "portfolio": models, "plan_budget": budget,
        "steps": [f"1. Entraîner {len(models)} modèles et les comparer (même split, même prétraitement, même métrique).",
                  f"2. Optimiser le meilleur ({budget['trials']} essais, {budget['max_minutes']} min max).",
                  "3. Test final et enregistrement : approbation individuelle de l'utilisateur (L3), jamais automatique."],
        "approval": "Une approbation de plan (L2, budget ci-dessus, portée lignée) est requise avant toute exécution.",
    }
    res.evidence.append(ev("rule", res.refs["version_id"], f"Plan Auto : {', '.join(models)} ; budget {budget}"))
    return res


# ------------------------------------------------------------------ 2. run request (E4 executes)
class RunArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workflow_id: Optional[str] = Field(None, description="Id wf_… ; par défaut le workflow du contexte.")
    version_id: Optional[str] = Field(None, description="Id wfv_… ; par défaut la dernière version.")
    reuse_from_execution_id: Optional[str] = Field(None, description="Id exec_… dont les nœuds inchangés sont réutilisés.")


def runs_requested(project_id: str, turn_id: Optional[str]) -> Dict[str, int]:
    since = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=24)
    today = audit.events(project_id, action=RUN_ACTION, outcome="ok", since=since)
    return {"turn": sum(1 for e in today if turn_id and e["request_id"] == turn_id), "day": len(today)}


def run_gate(ctx: ToolContext):
    n = runs_requested(ctx.project_id, ctx.turn_id)
    return policy.assistant_may_request_execution(ctx.mode, n["turn"], n["day"])


_RAN = ("queued", "running", "succeeded")


def _launch_target(a: RunArgs, ctx: ToolContext, active: List[Dict[str, Any]]):
    """(workflow, version id) to run: a real version named (a wfv_… given as workflow_id included), else the newest
    version the user approved directly that has not run, else the latest version of the workflow named or of an
    approved workflow. Ids the model invented ("v1") are ignored. E4 still refuses any version that is not approved."""
    wf_hint, v_id = a.workflow_id, a.version_id
    if wf_hint and wf_hint.startswith("wfv_"):   # live: the model put the version id in workflow_id
        wf_hint, v_id = None, v_id or wf_hint
    wfs = {}
    for w_id in [w["id"] for w in ctx.clients.list_workflows(ctx.project_id)]:
        cur = resolve_workflow(w_id, ctx)          # project scope check
        ran = {x.get("workflow_version_id") for x in ctx.clients.list_executions(w_id) if x.get("status") in _RAN}
        wfs[w_id] = (cur, {v["id"] for v in cur["versions"]} | {cur["version"]["id"]}, ran)
    if wf_hint not in wfs:
        wf_hint = None
    hit = next((w for w, (_, vs, _) in wfs.items() if v_id in vs), None) if v_id else None
    if hit:
        if v_id in wfs[hit][2]:
            raise ToolDenied(f"La version {v_id} a déjà été exécutée : rien de nouveau à lancer.")
        return wfs[hit][0]["workflow"], v_id
    newest = sorted(active, key=lambda x: x.get("created_at") or "", reverse=True)
    for appr in newest:   # the user's own approval beats the model's guess of a workflow
        v = appr.get("workflow_version_id")
        w = next((w for w, (_, vs, ran) in wfs.items() if v in vs and v not in ran), None)
        if w:
            return wfs[w][0]["workflow"], v
    # a tuning version derived from the approved plan is covered by its lineage approval: E4 decides
    order = [wf_hint] if wf_hint else list(dict.fromkeys(
        w for appr in newest for w, (_, vs, _) in wfs.items() if appr.get("workflow_version_id") in vs))
    for w in order:
        cur, _, ran = wfs[w]
        if cur["version"]["id"] not in ran:
            return cur["workflow"], cur["version"]["id"]
    raise ToolDenied("Aucune version approuvée qui n'a pas encore été exécutée : approuvez d'abord le plan dans le Studio.")


def request_execution(a: RunArgs, ctx: ToolContext) -> ToolResult:
    active = [x for x in reversed(ctx.clients.list_approvals())   # newest last in E4's list: equal dates keep that order
              if x.get("project_id") == ctx.project_id and x.get("status", "active") == "active"]
    wf, v_id = _launch_target(a, ctx, active)
    approvals = [x["id"] for x in active]
    try:
        e = ctx.clients.create_execution(v_id, approvals, idempotency_key=f"e3:{ctx.turn_id}:{v_id}",
                                         reuse_from_execution_id=a.reuse_from_execution_id)
    except ServiceError as err:
        if err.status != 403:
            raise
        missing = (err.details or {}).get("missing") or []
        audit.record(ctx.project_id, RUN_ACTION, resource_ref=v_id, outcome="refused", reason=err.message,
                     request_id=ctx.turn_id)
        data = {"status": "approval_required", "workflow_id": wf["id"], "version_id": v_id, "code": err.code,
                "message": "E4 n'a rien lancé : l'utilisateur doit d'abord approuver dans le Studio.",
                "missing": [{"operation_class": m.get("operation_class"), "kind": m.get("kind"), "node_ids": m.get("node_ids")}
                            for m in missing]}
        return ToolResult(data, [ev("rule", v_id, f"E4 : {err.code} — {err.message}")], {"workflow_id": wf["id"], "version_id": v_id})
    exec_id = e.get("id") or e.get("execution_id")
    audit.record(ctx.project_id, RUN_ACTION, resource_ref=exec_id, request_id=ctx.turn_id)
    data = {"status": e.get("status", "queued"), "execution_id": exec_id, "workflow_id": wf["id"], "version_id": v_id,
            "reuse_from_execution_id": a.reuse_from_execution_id,
            "message": "Exécution acceptée par E4 (approbations vérifiées) ; suivez-la dans le Studio."}
    return ToolResult(data, [ev("execution", exec_id, f"Exécution {exec_id} demandée à E4 : {data['status']}")],
                      {"workflow_id": wf["id"], "version_id": v_id, "execution_id": exec_id})


# ------------------------------------------------------------------ 3. tuning of the best model
class TuneArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    execution_id: Optional[str] = Field(None, description="Id exec_… terminée ; par défaut l'exécution qui a produit le run visé.")
    workflow_id: Optional[str] = None
    run_id: Optional[str] = Field(None, description="Id run_… du modèle à optimiser ; par défaut le meilleur run de l'utilisateur.")


def _ref(node_run: Dict[str, Any], port: str) -> Optional[str]:
    return next((x["ref"] for x in node_run.get("result_refs") or [] if x.get("port") == port), None)


def derive_tuning_version(a: TuneArgs, ctx: ToolContext) -> ToolResult:
    if (a.run_id or "").startswith("exec_"):   # live: the model passed the execution's id as the run id
        a.execution_id, a.run_id = a.execution_id or a.run_id, None
    if a.run_id and a.run_id not in (ctx.user_text or ""):   # live: the model took the weak run's id from the history
        a.run_id, target_run = None, best_run(ctx)
    else:
        target_run = ctx.clients.experiment(a.run_id) if a.run_id else None
    exec_id = a.execution_id or ctx.execution_id or (target_run or {}).get("execution_id")
    if not exec_id and not a.workflow_id:   # the run "my model" means, not the latest workflow (often a fresh draft)
        target_run = best_run(ctx)
        exec_id = (target_run or {}).get("execution_id")
    if exec_id:
        e = ctx.clients.execution(exec_id)
    else:
        wf_ids = [resolve_workflow(a.workflow_id, ctx)["workflow"]["id"]] if a.workflow_id else \
            [w["id"] for w in ctx.clients.list_workflows(ctx.project_id)]
        xs = sorted((x for w in wf_ids for x in ctx.clients.list_executions(w) if x.get("status") == "succeeded"),
                    key=lambda x: x.get("created_at") or "")
        if not xs:
            raise wb.BuildError("Aucune exécution terminée avec succès dans ce projet : lancez d'abord le portefeuille de modèles.")
        e = xs[-1]
    wf = resolve_workflow(e["workflow_id"], ctx)["workflow"]          # project scope check
    if e.get("status") != "succeeded":
        raise wb.BuildError(f"L'exécution {e['id']} n'est pas terminée avec succès (statut : {e.get('status')}).")
    spec = ctx.clients.workflow_version(wf["id"], e["workflow_version_id"])["spec"]
    runs = {r["node_id"]: r for r in e.get("node_runs") or []}
    cmp_ = wb.nodes_of(spec, "eval.compare")
    best = _ref(runs.get(cmp_[0]["id"], {}), "best") if cmp_ else None
    if target_run and target_run.get("execution_id") == e["id"]:
        best = target_run["id"]   # the model the user means, even if eval.compare preferred another one
    if wb.nodes_of(spec, "train.tune") and any(_ref(runs.get(n["id"], {}), "run") == best for n in wb.nodes_of(spec, "train.tune")):
        raise wb.BuildError(f"Le run {best} est déjà le résultat d'un tuning : le refaire n'apporterait presque rien. "
                            "Proposez plutôt d'autres modèles (propose_auto_plan) ou davantage de données.")
    if not best:
        raise wb.BuildError("Pas de meilleur modèle (sortie « best » de eval.compare) dans cette exécution.")
    winner = next((n for n in wb.nodes_of(spec, "train.model") if _ref(runs.get(n["id"], {}), "run") == best), None)
    if winner is None:
        raise wb.BuildError(f"Le meilleur run {best} ne provient d'aucun nœud train.model de cette version.")
    if wb.nodes_of(spec, "train.tune"):
        raise wb.BuildError("Cette version contient déjà une étape de tuning.")
    asked = user_tuning(ctx)
    new = wb.add_tuning(spec, winner["id"], {"trials": asked["trials"], "max_minutes": asked["max_minutes"]} if asked
                        else dict(policy.AUTO_TUNE_BUDGET))
    model_id = winner["params"]["model_id"]
    change = f"Tuning de {model_id} (meilleur run {best}, {policy.AUTO_TUNE_BUDGET['trials']} essais)"
    r = ctx.clients.create_version(wf["id"], e["workflow_version_id"], new, f"IA : {change}"[:80])
    res = _saved(ctx, wf["id"], r["version_id"], e["workflow_version_id"], new, change, wf.get("name"))
    res.data.update(best_run_id=best, tuned_model=model_id, reuse_from_execution_id=e["id"],
                    budget_needed=policy.budget_needs(new))
    res.evidence.append(ev("execution", e["id"], f"Meilleur run de la comparaison : {best} ({model_id})"))
    res.refs["execution_id"] = e["id"]
    return res


def register_auto_tools(reg: Registry) -> None:
    reg.add(Tool("propose_auto_plan", "Mode Auto : crée un BROUILLON avec un portefeuille de 3 modèles comparés et indique le budget "
                 "du plan à faire approuver. N'exécute rien.", AutoPlanArgs, "L1", "E4", propose_auto_plan, mutates=True))
    reg.add(Tool("request_execution", "Mode Auto uniquement : demande à E4 d'exécuter une version. E4 vérifie les approbations "
                 "et refuse si l'utilisateur doit encore approuver.",
                 RunArgs, "L1", "E4", request_execution, gate=run_gate))
    reg.add(Tool("derive_tuning_version", "Après une exécution réussie : ajoute le tuning du meilleur modèle (sortie best de "
                 "eval.compare) dans une nouvelle version, qui réutilise l'exécution. N'exécute rien.",
                 TuneArgs, "L1", "E4", derive_tuning_version, mutates=True))
