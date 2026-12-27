"""L0 read-only tools over E1 (datasets), E2 (models, experiments) and E4 (node catalog, workflows).

Data minimisation (spec §2): only metadata, schemas and aggregates reach the LLM — never dataset rows.
Project scoping: every resource is checked against the caller's project before being returned.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..clients import ServiceError
from ..contracts import contracts
from ..metric_check import labeled
from .registry import Registry, Tool, ToolContext, ToolDenied, ToolResult

TaskName = Literal[tuple(contracts.TASKS)]  # type: ignore[valid-type]


class NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetVersionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_version_id: Optional[str] = Field(None, description="Id dsv_… ; par défaut le dataset du contexte.")


class TaskArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: TaskName = Field(description="Type de pipeline.")


class RunArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str = Field(description="Id du run d'expérience (run_…).")

    @field_validator("run_id")
    @classmethod
    def _prefixed(cls, v: str) -> str:   # live: the model wrote "3fc6ef45" for run_3fc6ef45
        return f"run_{v}" if re.fullmatch(r"[0-9a-f]{6,}", v) else v


class WorkflowArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workflow_id: Optional[str] = Field(None, description="Id wf_… ; par défaut le workflow du contexte.")


def ev(source_type: str, source_id: str, summary: str) -> Dict[str, str]:
    return {"source_type": source_type, "source_id": source_id, "summary": summary[:200]}


# ------------------------------------------------------------------ helpers (also used by workflow tools)
def resolve_dsv(dsv_id: Optional[str], ctx: ToolContext) -> Dict[str, Any]:
    dsv_id = dsv_id or ctx.dataset_version_id
    if not dsv_id:
        raise ToolDenied("Aucun dataset précisé : appelez d'abord list_datasets pour obtenir un dataset_version_id.")
    try:
        v = ctx.clients.dataset_version(dsv_id)
    except ServiceError as e:
        if e.status == 404:
            known = [d.get("latest_version_id") for d in ctx.clients.list_datasets(ctx.project_id)]
            raise ServiceError(e.owner, 404, "NOT_FOUND", f"Dataset introuvable : {dsv_id} "
                                                          f"(ids valides du projet : {', '.join(k for k in known if k)}).") from e
        raise
    if v.get("project_id") != ctx.project_id:
        raise ToolDenied(f"Le dataset {dsv_id} n'appartient pas au projet {ctx.project_id}.")
    return v


def resolve_workflow(wf_id: Optional[str], ctx: ToolContext) -> Dict[str, Any]:
    """Workflow + its latest version (spec included)."""
    wf_id = wf_id or ctx.workflow_id
    if not wf_id:
        raise ToolDenied("Aucun workflow précisé : appelez d'abord list_workflows.")
    try:
        d = ctx.clients.workflow(wf_id)
    except ServiceError as e:
        if e.status == 404:
            hint = f"le workflow courant est {ctx.workflow_id}" if ctx.workflow_id else "appelez list_workflows"
            raise ServiceError(e.owner, 404, "NOT_FOUND", f"Workflow introuvable : {wf_id} ({hint}).") from e
        raise
    wf = d.get("workflow") or d
    if wf.get("project_id") != ctx.project_id:
        raise ToolDenied(f"Le workflow {wf_id} n'appartient pas au projet {ctx.project_id}.")
    version = ctx.clients.workflow_version(wf_id, wf["latest_version_id"])
    return {"workflow": wf, "version": version, "versions": d.get("versions", [])}


def node_label(t: str) -> str:
    return contracts.NODE_TYPE_BY_ID[t]["label"] if t in contracts.NODE_TYPE_BY_ID else t


def summarize_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    nodes = []
    for n in spec.get("nodes", []):
        p = n.get("params") or {}
        item: Dict[str, Any] = {"id": n["id"], "type": n["type"], "label": node_label(n["type"])}
        if n["type"] == "data.dataset":
            item["dataset_version_id"] = p.get("dataset_version_id")
        elif n["type"] == "data.split":
            item.update({k: p.get(k) for k in ("strategy", "test_ratio", "cv_folds", "target") if p.get(k) is not None})
        elif n["type"] == "data.preprocess":
            item["steps"] = [{"type": s.get("type"), "columns": s.get("columns") or []} for s in p.get("steps") or []]
            item["n_steps"] = len(item["steps"])
        elif n["type"] in ("train.model", "train.tune"):
            item.update({"model_id": p.get("model_id"), "primary_metric": p.get("primary_metric")})
        elif n["type"] == "model.register":
            item["name"] = p.get("name")
        nodes.append(item)
    edges = [f"{e['from']['node']}.{e['from']['port']} -> {e['to']['node']}.{e['to']['port']}" for e in spec.get("edges", [])]
    meta = spec.get("metadata") or {}
    return {"task": meta.get("task"), "target": meta.get("target"), "objective": meta.get("objective"),
            "origin": meta.get("origin"), "n_nodes": len(nodes), "n_edges": len(edges),
            "n_models": sum(1 for n in nodes if n["type"] in ("train.model", "train.tune")),
            "n_preprocessing_steps": sum(n.get("n_steps", 0) for n in nodes), "nodes": nodes, "edges": edges}


# ------------------------------------------------------------------ E1
def list_datasets(_: NoArgs, ctx: ToolContext) -> ToolResult:
    rows = ctx.clients.list_datasets(ctx.project_id)
    data = [{"dataset_id": d["id"], "name": d.get("name"), "dataset_version_id": d.get("latest_version_id"),
             "rows": d.get("rows"), "columns": d.get("columns"), "status": d.get("status")} for d in rows]
    return ToolResult({"project_id": ctx.project_id, "n_datasets": len(data), "datasets": data},
                      [ev("dataset", d["dataset_version_id"] or d["dataset_id"], f"{d['name']} : {d['rows']} lignes, {d['columns']} colonnes")
                       for d in data])


def get_dataset_schema(a: DatasetVersionArgs, ctx: ToolContext) -> ToolResult:
    v = resolve_dsv(a.dataset_version_id, ctx)
    cols = [{"name": c["name"], "dtype": c["dtype"]} for c in v.get("schema") or []]
    return ToolResult({"dataset_version_id": v["id"], "name": v.get("name"), "rows": v.get("rows"),
                       "n_columns": len(cols), "columns": cols},
                      [ev("dataset", v["id"], f"Schéma de {v.get('name')} : {len(cols)} colonnes, {v.get('rows')} lignes")])


def get_dataset_profile(a: DatasetVersionArgs, ctx: ToolContext) -> ToolResult:
    v = resolve_dsv(a.dataset_version_id, ctx)
    p = ctx.clients.dataset_profile(v["dataset_id"], v["id"])
    keep = ("name", "dtype", "missing_pct", "unique", "mean", "std", "min", "max", "top")
    cols = [{k: c.get(k) for k in keep if c.get(k) is not None} for c in p.get("columns", [])]
    missing = [c for c in cols if (c.get("missing_pct") or 0) > 0]
    alerts = [{"code": x.get("code"), "severity": x.get("severity"), "column": x.get("column"), "message": x.get("message")}
              for x in p.get("alerts", [])]
    evidence = [ev("profile", v["id"], f"Profil E1 : {p.get('rows')} lignes, {len(cols)} colonnes, {len(alerts)} alerte(s)")]
    evidence += [ev("profile", f"{v['id']}#{c['name']}", f"{c['name']} : {c['missing_pct']} % manquants") for c in missing]
    evidence += [ev("profile", f"{v['id']}#{x['column']}", f"{x['code']} : {x['message']}") for x in alerts]
    return ToolResult({"dataset_version_id": v["id"], "name": v.get("name"), "rows": p.get("rows"),
                       "n_columns": len(cols), "n_columns_with_missing": len(missing), "columns": cols,
                       "alerts": alerts, "computed_by": p.get("computed_by")}, evidence)


# ------------------------------------------------------------------ E2
def list_models(a: TaskArgs, ctx: ToolContext) -> ToolResult:
    models = ctx.clients.model_catalog(a.task)
    data = [{"model_id": m["id"], "label": m.get("label"), "family": m.get("family"),
             "deep_learning": bool(m.get("deep_learning")), "available": not m.get("disabled")} for m in models]
    return ToolResult({"task": a.task, "n_models": len(data), "models": data},
                      [ev("rule", f"catalog:{a.task}", f"Catalogue E2 ({a.task}) : {len(data)} modèles")])


def _score(metrics: Optional[Dict[str, Any]], metric: Optional[str]) -> Optional[float]:
    v = (metrics or {}).get(metric)
    return v if isinstance(v, (int, float)) else None


def run_score(r: Dict[str, Any]) -> Tuple[Optional[str], Optional[float]]:
    """("test", score) when the run was scored on the held-out test set, else ("validation", CV score)."""
    t = _score(r.get("test_metrics"), r.get("primary_metric"))
    return ("test", t) if t is not None else ("validation", _score(r.get("metrics"), r.get("primary_metric")))


def pick_best(runs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Best E2 run: test scores outrank validation-only scores; then the primary metric in its direction."""
    scored = [r for r in runs if run_score(r)[1] is not None]
    if not scored:
        return None
    sign = lambda r: -1 if contracts.metric_direction(r["primary_metric"]) == "minimize" else 1   # noqa: E731
    return max(scored, key=lambda r: (run_score(r)[0] == "test", sign(r) * run_score(r)[1]))


def run_notes(r: Dict[str, Any]) -> List[str]:
    """Facts the model must not get wrong, computed here rather than left to its reading of the numbers."""
    cv, test, m = r.get("metrics") or {}, r.get("test_metrics") or {}, r.get("primary_metric")
    notes = []
    if not test:
        notes.append("Pas encore évalué sur le jeu de test (test final non exécuté) : les scores sont ceux de la "
                     "validation croisée sur l'entraînement. Cela ne veut pas dire qu'il n'y a pas eu de validation croisée.")
    perfect = [k for k, v in cv.items() if v == 1 and k not in ("brier_score", "log_loss")]
    if perfect:
        notes.append(f"Score exactement 1.0 en validation croisée pour : {', '.join(perfect)}. À confirmer sur le test "
                     "(surapprentissage ou jeu trop petit ou trop facile possible).")
    not_perfect = [f"{k} {v}" for k, v in cv.items() if isinstance(v, (int, float)) and v < 1 and k not in ("brier_score", "log_loss")]
    if not_perfect:
        notes.append(f"Scores de validation croisée inférieurs à 1.0 (donc pas parfaits) : {', '.join(not_perfect)}.")
    for label, ms in (("validation croisée", cv), ("test", test)):
        if ms.get("balanced_accuracy") is not None and ms["balanced_accuracy"] <= 0.5:
            notes.append(f"balanced_accuracy {ms['balanced_accuracy']} en {label} : le modèle prédit surtout la classe "
                         "majoritaire (pas mieux que le hasard). Ce n'est pas du surapprentissage : le modèle n'a pas appris "
                         "à séparer les classes (sous-apprentissage ou classes déséquilibrées).")
    if test and m and (v := _score(cv, m)) is not None and (t := _score(test, m)) is not None:
        if v - t > 0.1:
            notes.append(f"{m} chute de {v} (validation croisée) à {t} (test) : surapprentissage probable.")
        elif t - v > 0.02:
            notes.append(f"{m} est meilleur sur le test ({t}) qu'en validation croisée ({v}) : ce n'est pas du "
                         "surapprentissage (jeu de test petit ou plus facile).")
    c = (r.get("params") or {}).get("C")
    if isinstance(c, (int, float)) and c <= 0.01:
        notes.append(f"C = {c} : régularisation très forte (plus C est petit, plus elle est forte), sous-apprentissage "
                     "probable. Piste : augmenter C (moins de régularisation), surtout pas la renforcer.")
    elif isinstance(c, (int, float)) and c >= 100:
        notes.append(f"C = {c} : régularisation très faible, risque de surapprentissage. Piste : diminuer C.")
    if (r.get("name") or "").endswith(" Best"):
        notes.append("Ce modèle est déjà le résultat d'un tuning : ne propose pas de le régler à nouveau ; proposer "
                     "d'autres modèles ou davantage de données.")
    return notes


def run_view(r: Dict[str, Any]) -> Dict[str, Any]:
    """One E2 run as the model sees it: validation and test scores apart, with the computed notes."""
    basis, score = run_score(r)
    return {"run_id": r["id"], "model_id": r.get("model_id"), "primary_metric": r.get("primary_metric"),
            "validation_metrics": labeled(r.get("metrics")), "test_metrics": labeled(r.get("test_metrics")),
            "test_evaluated": bool(r.get("test_metrics")), "score": score, "score_on": basis, "notes": run_notes(r)}


def run_summary(r: Dict[str, Any]) -> str:
    m, (basis, score) = r.get("primary_metric"), run_score(r)
    where = "sur le jeu de test" if basis == "test" else "en validation croisée"
    return f"{r.get('model_id')} ({r['id']}) : {m} {score} {where}"


# shortcut: per-process cache that only grows (one entry per execution), fine for one service process; move to the DB if it grows large
_EXEC_TARGET: Dict[str, Optional[str]] = {}


def _run_targets(ctx: ToolContext, runs: List[Dict[str, Any]]) -> Dict[str, str]:
    """execution_id -> target of the version it ran (E2 runs do not carry the target). An execution never changes, so
    each one is read once: before, every question re-read every workflow of the project (~18 s on e2e-run2)."""
    for x in {r.get("execution_id") for r in runs} - set(_EXEC_TARGET) - {None}:
        try:
            e = ctx.clients.execution(x)
            spec = ctx.clients.workflow_version(e["workflow_id"], e["workflow_version_id"]).get("spec") or {}
            _EXEC_TARGET[x] = (spec.get("metadata") or {}).get("target")
        except ServiceError as err:   # gone for good (404) is remembered; anything else is retried next time
            if err.status == 404:
                _EXEC_TARGET[x] = None
        except Exception:   # noqa: BLE001 - an execution we cannot read only loses its scoping
            continue
    return {r["execution_id"]: _EXEC_TARGET[r["execution_id"]] for r in runs if _EXEC_TARGET.get(r.get("execution_id"))}


def list_experiments(_: NoArgs, ctx: ToolContext) -> ToolResult:
    runs = [r for r in ctx.clients.experiments(ctx.project_id) if r.get("project_id") == ctx.project_id]
    text = (ctx.user_text or "").lower()
    targets = _run_targets(ctx, runs) if text and runs else {}
    named = {t for t in targets.values() if re.search(rf"(?<!\w){re.escape(t.lower())}(?!\w)", text)}
    pool = [r for r in runs if targets.get(r.get("execution_id")) in named] or runs
    # scores of different metrics (tasks, datasets) are never ranked together: the latest run's metric decides
    metric = max(pool, key=lambda r: r.get("created_at") or "").get("primary_metric") if pool else None
    compared = [r for r in pool if r.get("primary_metric") == metric]
    best = pick_best(compared)
    shown = compared if named else runs   # a question about one target never lists the runs of another
    tested = [r for r in runs if r.get("test_metrics")]
    # the agent cuts a tool result at 6000 characters: the computed answer comes first, then one short line per run
    data = {"project_id": ctx.project_id, "target": ", ".join(sorted(named)) or None, "best_run_id": best["id"] if best else None,
            "best_run": run_view(best) if best else None,
            "best_run_rule": "Les runs évalués sur le jeu de test passent avant ceux qui n'ont qu'une validation croisée ; "
                             "ensuite la métrique principale. Seuls les runs de la cible demandée (champ target) et de la même métrique "
                             "principale sont comparés.",
            "n_runs": len(runs), "n_test_evaluated": len(tested),
            "test_evaluated_runs": [run_summary(r) for r in tested],
            "runs": [run_summary(r) for r in shown]}
    lead = [ev("run", best["id"], "Meilleur run" + (f" pour {data['target']}" if named else "") + f" : {run_summary(best)}")] if best else []
    return ToolResult(data, lead + [ev("run", r["id"], run_summary(r)) for r in shown if r is not best])


def get_experiment(a: RunArgs, ctx: ToolContext) -> ToolResult:
    r = ctx.clients.experiment(a.run_id)
    if r.get("project_id") != ctx.project_id:
        raise ToolDenied(f"Le run {a.run_id} n'appartient pas au projet {ctx.project_id}.")
    keep = ("name", "params", "metrics_std", "split_id", "preprocess_spec_id", "execution_id", "workflow_version_id",
            "duration_s", "seed")
    data = {**run_view(r), **{k: r.get(k) for k in keep if r.get(k) is not None}}
    return ToolResult(data, [ev("run", r["id"], run_summary(r))])


# ------------------------------------------------------------------ E4 (read)
def list_node_types(_: NoArgs, ctx: ToolContext) -> ToolResult:
    cat = ctx.clients.node_types()
    data = [{"type": n["type"], "label": n.get("label"), "operation_class": n.get("operation_class"),
             "inputs": [f"{p['name']}:{p['type']}" for p in n.get("input_ports", [])],
             "outputs": [f"{p['name']}:{p['type']}" for p in n.get("output_ports", [])],
             "required_params": (n.get("params_schema") or {}).get("required", [])} for n in cat.get("node_types", [])]
    return ToolResult({"catalog_version": cat.get("catalog_version"), "node_types": data},
                      [ev("rule", f"node-types:{cat.get('catalog_version')}", f"Catalogue de nœuds E4 : {len(data)} types")])


def list_workflows(_: NoArgs, ctx: ToolContext) -> ToolResult:
    rows = ctx.clients.list_workflows(ctx.project_id)
    data = [{"workflow_id": w["id"], "name": w.get("name"), "latest_version_id": w.get("latest_version_id"),
             "versions": w.get("versions_count"), "etat_validation": (w.get("latest") or {}).get("readiness"),
             "origin": (w.get("latest") or {}).get("origin")} for w in rows]
    return ToolResult({"project_id": ctx.project_id, "n_workflows": len(data), "workflows": data},
                      [ev("rule", w["workflow_id"], f"Workflow « {w['name']} » ({w['versions']} version(s))") for w in data])


def get_workflow(a: WorkflowArgs, ctx: ToolContext) -> ToolResult:
    r = resolve_workflow(a.workflow_id, ctx)
    wf, v = r["workflow"], r["version"]
    summary = summarize_spec(v["spec"])
    data = {"workflow_id": wf["id"], "name": wf.get("name"), "version_id": v["id"], "version_label": v.get("label"),
            "versions": len(r["versions"]), "etat_validation": v.get("readiness"), **summary}
    return ToolResult(data, [ev("rule", v["id"], f"Version {v.get('label')} de « {wf.get('name')} » : "
                                                 f"{summary['n_nodes']} nœuds, {summary['n_edges']} liens")],
                      {"workflow_id": wf["id"], "version_id": v["id"]})


class ExecutionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    execution_id: Optional[str] = Field(None, description="Id exec_… ; par défaut la dernière exécution du workflow courant.")
    workflow_id: Optional[str] = Field(None, description="Id wf_… ; par défaut le workflow du contexte.")


def _diagnostic(err: Dict[str, Any]) -> Optional[str]:
    """Readable cause from the upstream error body (e.g. 'body.split_spec : Field required')."""
    raw = err.get("diagnostic")
    if not raw:
        return None
    try:
        body = json.loads(raw)
    except (TypeError, ValueError):
        return str(raw)[:300]
    errs = ((body.get("details") or {}).get("errors") or []) if isinstance(body, dict) else []
    if errs:
        return " ; ".join(f"{'.'.join(str(p) for p in e.get('loc', []))} : {e.get('msg')}" for e in errs[:5])
    return (body.get("message") if isinstance(body, dict) else None) or str(raw)[:300]


def _node_runs(e: Dict[str, Any], spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    types = {n["id"]: n["type"] for n in spec.get("nodes", [])}
    out = []
    for r in e.get("node_runs", []):
        t = types.get(r["node_id"], "?")
        item: Dict[str, Any] = {"node_id": r["node_id"], "type": t, "label": node_label(t), "status": r["status"]}
        if r.get("cached"):
            item["cached"] = True
        err = r.get("error") or {}
        if err:
            item["error_code"], item["error_message"] = err.get("code"), err.get("message")
            cause = _diagnostic(err)
            if cause:
                item["cause"] = cause
            nt = contracts.NODE_TYPE_BY_ID.get(t, {})
            if err.get("code") != "UPSTREAM_NOT_SUCCEEDED" and nt.get("adapter"):
                item["rejected_by"] = f"{nt.get('owner')} ({nt['adapter']})"
        out.append(item)
    return out


def list_executions(a: WorkflowArgs, ctx: ToolContext) -> ToolResult:
    wf = resolve_workflow(a.workflow_id, ctx)["workflow"]
    xs = sorted(ctx.clients.list_executions(wf["id"]), key=lambda x: x.get("created_at") or "")
    data = [{"execution_id": x["id"], "status": x["status"], "version_id": x.get("workflow_version_id"),
             "created_at": x.get("created_at"),
             "failed_nodes": [r["node_id"] for r in x.get("node_runs", []) if r["status"] == "failed"]} for x in xs]
    return ToolResult({"workflow_id": wf["id"], "n_executions": len(data), "executions": data},
                      [ev("execution", x["execution_id"], f"Exécution {x['execution_id']} : {x['status']}") for x in data[-5:]],
                      {"workflow_id": wf["id"]})


def get_execution(a: ExecutionArgs, ctx: ToolContext) -> ToolResult:
    exec_id = a.execution_id or (ctx.execution_id if not a.workflow_id else None)
    if exec_id:
        e = ctx.clients.execution(exec_id)
        wf_id = e.get("workflow_id")
    else:
        wf_id = resolve_workflow(a.workflow_id, ctx)["workflow"]["id"]
        xs = sorted(ctx.clients.list_executions(wf_id), key=lambda x: x.get("created_at") or "")
        if not xs:
            return ToolResult({"workflow_id": wf_id, "n_executions": 0, "message": "Aucune exécution pour ce workflow."},
                              [ev("rule", wf_id, "Aucune exécution enregistrée dans E4")], {"workflow_id": wf_id})
        e = xs[-1]
    r = resolve_workflow(wf_id, ctx)  # project scope check + spec for node types
    version = ctx.clients.workflow_version(wf_id, e["workflow_version_id"]) if e.get("workflow_version_id") else r["version"]
    runs = _node_runs(e, version.get("spec") or {})
    failed = [n for n in runs if n["status"] == "failed"]
    data = {"execution_id": e["id"], "workflow_id": wf_id, "version_id": e.get("workflow_version_id"), "status": e["status"],
            "created_at": e.get("created_at"), "finished_at": e.get("finished_at"),
            "n_nodes": len(runs), "n_failed": len(failed), "n_skipped": sum(1 for n in runs if n["status"] == "skipped"),
            "first_failure": failed[0] if failed else None, "nodes": runs}
    # the runs this execution trained, with their real scores, and the one eval.compare picked
    best = next((ref["ref"] for nr in e.get("node_runs") or [] for ref in nr.get("result_refs") or []
                 if ref.get("port") == "best"), None)
    raw = [x for x in ctx.clients.experiments(ctx.project_id) if x.get("execution_id") == e["id"]]
    trained = [{**run_view(x), "params": x.get("params"), "best": x["id"] == best} for x in raw]
    data.update({"best_run_id": best, "runs": trained})
    if best:
        data["final_test_note"] = (f"Le test final ne s'applique qu'au run retenu par la comparaison ({best}) ; ne conseille "
                                   "pas de lancer le test final sur un autre modèle de cette exécution.")
    evidence = [ev("execution", e["id"], f"Exécution {e['id']} : {e['status']}")]
    evidence += [ev("run", x["id"], run_summary(x)) for x in raw]
    evidence += [ev("execution", f"{e['id']}#{n['node_id']}", f"{n['label']} ({n['node_id']}) : {n.get('error_code')} — "
                                                              f"{n.get('cause') or n.get('error_message')}") for n in failed]
    return ToolResult(data, evidence, {"workflow_id": wf_id, "execution_id": e["id"]})


def register_read_tools(reg: Registry) -> None:
    add = lambda *a, **k: reg.add(Tool(*a, **k))  # noqa: E731
    add("list_datasets", "Liste les datasets du projet (ids, lignes, colonnes).", NoArgs, "L0", "E1", list_datasets)
    add("get_dataset_schema", "Colonnes et types d'un dataset.", DatasetVersionArgs, "L0", "E1", get_dataset_schema)
    add("get_dataset_profile", "Profil statistique E1 d'un dataset : valeurs manquantes, cardinalité, min/max/moyenne, alertes.",
        DatasetVersionArgs, "L0", "E1", get_dataset_profile)
    add("list_models", "Modèles du catalogue E2 compatibles avec un type de pipeline.", TaskArgs, "L0", "E2", list_models)
    add("list_experiments", "Runs d'expériences du projet et leurs métriques (E2).", NoArgs, "L0", "E2", list_experiments)
    add("get_experiment", "Détail d'un run d'expérience (E2).", RunArgs, "L0", "E2", get_experiment)
    add("list_node_types", "Catalogue des types de nœuds de workflow (E4) : ports et paramètres requis.", NoArgs, "L0", "E4", list_node_types)
    add("list_workflows", "Workflows du projet (E4).", NoArgs, "L0", "E4", list_workflows)
    add("get_workflow", "Contenu de la dernière version d'un workflow (nœuds, liens, cible, métrique).", WorkflowArgs, "L0", "E4", get_workflow)
    add("list_executions", "Historique des exécutions d'un workflow (statut, nœuds en échec).", WorkflowArgs, "L0", "E4", list_executions)
    add("get_execution", "Détail d'une exécution (par défaut la dernière) : statut de chaque nœud, erreur, cause et service qui a refusé. "
        "À utiliser pour toute question sur une erreur, un échec ou un résultat d'exécution.", ExecutionArgs, "L0", "E4", get_execution)
