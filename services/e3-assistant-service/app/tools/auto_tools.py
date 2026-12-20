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
from .read_tools import ev, resolve_workflow
from .registry import Registry, Tool, ToolContext, ToolDenied, ToolResult
from .workflow_tools import CreateWorkflowArgs, MetricId, TaskName, _saved, create_workflow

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


def best_run(ctx: ToolContext) -> Optional[Dict[str, Any]]:
    """The project's best run on its own primary metric (direction from the shared catalog)."""
    scored = [r for r in ctx.clients.experiments(ctx.project_id) if r.get("project_id") == ctx.project_id
              and isinstance((r.get("metrics") or {}).get(r.get("primary_metric")), (int, float))]
    if not scored:
        return None
    sign = lambda r: -1 if contracts.metric_direction(r["primary_metric"]) == "minimize" else 1   # noqa: E731
    return max(scored, key=lambda r: sign(r) * r["metrics"][r["primary_metric"]])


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
    inh = {} if a.target and a.dataset_version_id else _inherited(ctx, run)
    task = inh.get("task") or a.task
    models = portfolio(task, ctx.clients.model_catalog(task))
    if run and run.get("model_id") in {m["id"] for m in ctx.clients.model_catalog(task) if not m.get("disabled")}:
        models = list(dict.fromkeys([run["model_id"], *models]))[:policy.AUTO_PORTFOLIO_SIZE]   # the best model stays in
    if len(models) < 2:
        raise wb.BuildError(f"Pas assez de modèles disponibles pour un portefeuille ({', '.join(models) or 'aucun'}).")
    target = a.target or inh.get("target")
    res = create_workflow(CreateWorkflowArgs(task=task, dataset_version_id=a.dataset_version_id or inh.get("dataset_version_id"),
                                             target=target, primary_metric=a.primary_metric or inh.get("primary_metric"),
                                             models=models), ctx, with_register=False,
                          confirmed_target=bool(inh.get("target")) and not a.target)
    if run:
        res.data["best_run"] = {"run_id": run["id"], "model_id": run.get("model_id"), "primary_metric": run.get("primary_metric"),
                                "score": run["metrics"][run["primary_metric"]]}
    budget = plan_budget(len(models))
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


def request_execution(a: RunArgs, ctx: ToolContext) -> ToolResult:
    cur = resolve_workflow(a.workflow_id, ctx)          # project scope check
    wf = cur["workflow"]
    v_id = a.version_id or cur["version"]["id"]
    if a.version_id:
        ctx.clients.workflow_version(wf["id"], v_id)    # 404 if the version is not in this workflow
    approvals = [x["id"] for x in ctx.clients.list_approvals()
                 if x.get("project_id") == ctx.project_id and x.get("status", "active") == "active"]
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
    execution_id: Optional[str] = Field(None, description="Id exec_… terminée ; par défaut l'exécution courante ou la dernière du workflow.")
    workflow_id: Optional[str] = None


def _ref(node_run: Dict[str, Any], port: str) -> Optional[str]:
    return next((x["ref"] for x in node_run.get("result_refs") or [] if x.get("port") == port), None)


def derive_tuning_version(a: TuneArgs, ctx: ToolContext) -> ToolResult:
    exec_id = a.execution_id or ctx.execution_id
    if exec_id:
        e = ctx.clients.execution(exec_id)
    else:
        wf_id = resolve_workflow(a.workflow_id, ctx)["workflow"]["id"]
        xs = sorted(ctx.clients.list_executions(wf_id), key=lambda x: x.get("created_at") or "")
        if not xs:
            raise wb.BuildError("Aucune exécution terminée : lancez d'abord le portefeuille de modèles.")
        e = xs[-1]
    wf = resolve_workflow(e["workflow_id"], ctx)["workflow"]          # project scope check
    if e.get("status") != "succeeded":
        raise wb.BuildError(f"L'exécution {e['id']} n'est pas terminée avec succès (statut : {e.get('status')}).")
    spec = ctx.clients.workflow_version(wf["id"], e["workflow_version_id"])["spec"]
    runs = {r["node_id"]: r for r in e.get("node_runs") or []}
    cmp_ = wb.nodes_of(spec, "eval.compare")
    best = _ref(runs.get(cmp_[0]["id"], {}), "best") if cmp_ else None
    if not best:
        raise wb.BuildError("Pas de meilleur modèle (sortie « best » de eval.compare) dans cette exécution.")
    winner = next((n for n in wb.nodes_of(spec, "train.model") if _ref(runs.get(n["id"], {}), "run") == best), None)
    if winner is None:
        raise wb.BuildError(f"Le meilleur run {best} ne provient d'aucun nœud train.model de cette version.")
    if wb.nodes_of(spec, "train.tune"):
        raise wb.BuildError("Cette version contient déjà une étape de tuning.")
    new = wb.add_tuning(spec, winner["id"], dict(policy.AUTO_TUNE_BUDGET))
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
                 "et refuse si l'utilisateur doit encore approuver (budget : 1 par tour, 5 par 24 h).",
                 RunArgs, "L1", "E4", request_execution, gate=run_gate))
    reg.add(Tool("derive_tuning_version", "Après une exécution réussie : ajoute le tuning du meilleur modèle (sortie best de "
                 "eval.compare) dans une nouvelle version, qui réutilise l'exécution. N'exécute rien.",
                 TuneArgs, "L1", "E4", derive_tuning_version, mutates=True))
