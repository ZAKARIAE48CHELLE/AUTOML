"""Deterministic construction and editing of E4 WorkflowSpecs (the LLM chooses *what*, this code builds *how*).

Uses only the shared catalog (packages/contracts) — no second graph schema. Every edit is checked
locally (`check_structure`) before anything is sent to E4; E4's 4-layer validation remains the authority.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

from .contracts import contracts

STAGE_X = {"data.dataset": 0, "data.split": 1, "data.preprocess": 2, "train.model": 3, "train.tune": 3,
           "eval.compare": 4, "eval.final_test": 5, "model.register": 6}


class BuildError(ValueError):
    """The requested operation is not valid for this workflow/dataset (explained to the LLM and the user)."""


# ------------------------------------------------------------------ catalog helpers
def node_type(t: str) -> Dict[str, Any]:
    if t not in contracts.NODE_TYPE_BY_ID:
        raise BuildError(f"Type de nœud inconnu « {t} ».")
    return contracts.NODE_TYPE_BY_ID[t]


def in_ports(t: str) -> Dict[str, Dict[str, Any]]:
    return {p["name"]: p for p in node_type(t)["input_ports"]}


def out_ports(t: str) -> Dict[str, Dict[str, Any]]:
    return {p["name"]: p for p in node_type(t)["output_ports"]}


def model_defaults(model_id: str) -> Dict[str, Any]:
    props = (contracts.MODEL_BY_ID.get(model_id, {}).get("params_schema") or {}).get("properties") or {}
    return {k: s["default"] for k, s in props.items() if "default" in s}


def trainable_metrics(task: str) -> List[str]:
    """Metrics of the pipeline type that train.model's primary_metric enum also accepts (f1_macro included since the
    courtish merge); a metric outside that enum would be rejected by E4 at validation, so it is refused here first."""
    enum = (node_type("train.model").get("params_schema") or {}).get("properties", {}).get("primary_metric", {}).get("enum")
    return [m for m in contracts.pipeline_type(task)["metrics"] if not enum or m in enum]


def models_for(task: str) -> List[str]:
    return [m["id"] for m in contracts.MODELS if task in m["task"]]


# ------------------------------------------------------------------ spec helpers
def _next_id(items: List[Dict[str, Any]], prefix: str) -> str:
    nums = [int(i["id"][len(prefix):]) for i in items if i["id"].startswith(prefix) and i["id"][len(prefix):].isdigit()]
    return f"{prefix}{max(nums, default=0) + 1}"


def _node(spec: Dict[str, Any], t: str, params: Dict[str, Any], row: float = 0.0) -> Dict[str, Any]:
    n = {"id": _next_id(spec["nodes"], "n"), "type": t, "type_version": node_type(t)["version"], "params": params,
         "ui": {"x": STAGE_X.get(t, 3) * 250, "y": row * 150}}
    spec["nodes"].append(n)
    return n


def _edge(spec: Dict[str, Any], src: str, sport: str, dst: str, dport: str) -> Dict[str, Any]:
    e = {"id": _next_id(spec["edges"], "e"), "from": {"node": src, "port": sport}, "to": {"node": dst, "port": dport}}
    spec["edges"].append(e)
    return e


def nodes_of(spec: Dict[str, Any], t: str) -> List[Dict[str, Any]]:
    return [n for n in spec["nodes"] if n["type"] == t]


def find(spec: Dict[str, Any], node_id: str) -> Dict[str, Any]:
    n = next((n for n in spec["nodes"] if n["id"] == node_id), None)
    if n is None:
        raise BuildError(f"Nœud « {node_id} » absent du workflow (nœuds : {', '.join(x['id'] for x in spec['nodes'])}).")
    return n


def task_of(spec: Dict[str, Any]) -> str:
    return (spec.get("metadata") or {}).get("task") or "classification"


def objective_metric(spec: Dict[str, Any]) -> str:
    meta = spec.get("metadata") or {}
    m = (meta.get("objective") or {}).get("primary_metric")
    return m or contracts.pipeline_type(task_of(spec))["default_metric"]


# ------------------------------------------------------------------ local structural check (mirror of E4 V1–V4, V9, V11)
def check_structure(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    err = lambda code, msg, **kw: issues.append({"code": code, "severity": "error", "message": msg, **kw})  # noqa: E731
    nodes = {n["id"]: n for n in spec["nodes"]}
    for n in spec["nodes"]:
        if n["type"] not in contracts.NODE_TYPE_BY_ID:
            err("V9", f"Type inconnu « {n['type']} ».", node_id=n["id"])
            continue
        for req in (node_type(n["type"]).get("params_schema") or {}).get("required", []):
            if (n.get("params") or {}).get(req) in (None, ""):
                err("V4", f"Paramètre requis « {req} » manquant.", node_id=n["id"])
    incoming: Dict[Tuple[str, str], int] = {}
    for e in spec["edges"]:
        a, b = nodes.get(e["from"]["node"]), nodes.get(e["to"]["node"])
        if not a or not b or a["type"] not in contracts.NODE_TYPE_BY_ID or b["type"] not in contracts.NODE_TYPE_BY_ID:
            err("V2", f"Lien {e['id']} : nœud inexistant.")
            continue
        op, ip = out_ports(a["type"]).get(e["from"]["port"]), in_ports(b["type"]).get(e["to"]["port"])
        if not op or not ip:
            err("V2", f"Lien {e['id']} : port inexistant.", node_id=b["id"])
        elif op["type"] != ip["type"]:
            err("V2", f"Lien {e['id']} : types incompatibles ({op['type']} → {ip['type']}).", node_id=b["id"])
        key = (b["id"], e["to"]["port"])
        incoming[key] = incoming.get(key, 0) + 1
        if ip and not ip.get("multiple") and incoming[key] > 1:
            err("V2", f"Le port {e['to']['port']} de {b['id']} n'accepte qu'un lien.", node_id=b["id"])
    for n in spec["nodes"]:
        if n["type"] in contracts.NODE_TYPE_BY_ID:
            for p in node_type(n["type"])["input_ports"]:
                if (n["id"], p["name"]) not in incoming:
                    err("V3", f"Entrée « {p['name']} » de {n['id']} non connectée.", node_id=n["id"])
    succ: Dict[str, List[str]] = {}
    for e in spec["edges"]:
        succ.setdefault(e["from"]["node"], []).append(e["to"]["node"])
    state: Dict[str, int] = {}

    def cyclic(u: str) -> bool:
        state[u] = 1
        for v in succ.get(u, []):
            if state.get(v) == 1 or (state.get(v) is None and cyclic(v)):
                return True
        state[u] = 2
        return False
    if any(state.get(n) is None and cyclic(n) for n in nodes):
        err("V1", "Le graphe contient un cycle.")
    issues += [i for i in contracts.pipeline_type_issues(spec) if i.get("severity") == "error"]
    return issues


def ensure_valid(spec: Dict[str, Any]) -> None:
    issues = check_structure(spec)
    if issues:
        raise BuildError("Workflow refusé avant envoi à E4 : " + " ; ".join(i["message"] for i in issues[:5]))


# ------------------------------------------------------------------ operations
def build_workflow(task: str, dsv_id: str, schema: List[Dict[str, Any]], target: Optional[str],
                   metric: Optional[str], models: List[str], goal_id: Optional[str] = None,
                   with_register: bool = False) -> Dict[str, Any]:
    """dataset → split → preprocess → K models → compare, then with_register: → final test → register.
    The final test (L3) needs its own approval before any run (so Auto plans leave it out); promotion stays a click."""
    pt = contracts.pipeline_type(task)
    cols = {c["name"]: c for c in schema}
    needs_target = any(r["role"] == "target" and r["required"] for r in pt["roles"])
    if target is not None and target not in cols:
        raise BuildError(f"Colonne cible « {target} » absente du dataset (colonnes : {', '.join(cols)}).")
    roles = contracts.guess_roles(schema, task, target)
    if needs_target and not roles.get("target"):
        raise BuildError(f"Cible requise pour {pt['label']} : précisez la colonne à prédire ({', '.join(cols)}).")
    if needs_target:
        role = next(r for r in pt["roles"] if r["role"] == "target")
        dtype = cols[roles["target"]]["dtype"]
        if dtype not in role["dtypes"]:
            raise BuildError(f"La cible « {roles['target']} » ({dtype}) ne convient pas à {pt['label']} "
                             f"(types attendus : {', '.join(role['dtypes'])}).")
    metric = metric or pt["default_metric"]
    if metric not in trainable_metrics(task):
        raise BuildError(f"Métrique « {metric} » non adaptée à {pt['label']} (possibles : {', '.join(trainable_metrics(task))}).")
    models = list(dict.fromkeys(models or pt["template"]["models"]))
    bad = [m for m in models if m not in models_for(task)]
    if bad:
        raise BuildError(f"Modèle(s) incompatible(s) avec {pt['label']} : {', '.join(bad)} (possibles : {', '.join(models_for(task))}).")
    if len(models) > 5:
        raise BuildError("Au plus 5 modèles par proposition.")
    spec: Dict[str, Any] = {"schema_version": "1.0", "catalog_version": contracts.CATALOG_VERSION, "nodes": [], "edges": [],
                            "metadata": {"task": task, "origin": "ai",
                                         "objective": {"primary_metric": metric, "direction": contracts.metric_direction(metric)}}}
    if roles.get("target"):
        spec["metadata"]["target"] = roles["target"]
    if goal_id:
        spec["metadata"]["goal_id"] = goal_id
    ds = _node(spec, "data.dataset", {"dataset_version_id": dsv_id})
    split = _node(spec, "data.split", {"strategy": pt["default_split"], "test_ratio": 0.2, "cv_folds": 5, "seed": 42, **roles})
    prep = _node(spec, "data.preprocess", {"steps": contracts.template_steps(schema, task, roles)})
    _edge(spec, ds["id"], "dataset", split["id"], "dataset")
    _edge(spec, split["id"], "split", prep["id"], "split")
    trains = []
    for i, m in enumerate(models):
        t = _node(spec, "train.model", {"model_id": m, "params": model_defaults(m), "primary_metric": metric, "seed": 42},
                  row=i - (len(models) - 1) / 2)
        _edge(spec, split["id"], "split", t["id"], "split")
        _edge(spec, prep["id"], "spec", t["id"], "spec")
        trains.append(t)
    cmp_ = _node(spec, "eval.compare", {"min_succeeded": 1})
    for t in trains:
        _edge(spec, t["id"], "run", cmp_["id"], "runs")
    if with_register:   # register is fed by the final test (rule V8), not by compare
        final = _node(spec, "eval.final_test", {})
        reg = _node(spec, "model.register", {"name": f"{roles.get('target') or task}-{task}"})
        _edge(spec, cmp_["id"], "best", final["id"], "run")
        _edge(spec, final["id"], "run", reg["id"], "run")
    ensure_valid(spec)
    return spec


def add_preprocessing_step(spec: Dict[str, Any], schema: List[Dict[str, Any]], step_type: str,
                           columns: Optional[List[str]], params: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], str]:
    spec = copy.deepcopy(spec)
    task = task_of(spec)
    pt = contracts.pipeline_type(task)
    step = contracts.STEP_BY_TYPE.get(step_type)
    if not step:
        raise BuildError(f"Étape de prétraitement inconnue « {step_type} ».")
    if step_type not in pt["step_types"]:
        raise BuildError(f"Étape « {step['label']} » non adaptée à {pt['label']} (possibles : {', '.join(pt['step_types'])}).")
    cols = {c["name"]: c for c in schema}
    target = (spec.get("metadata") or {}).get("target")
    applies = step.get("applies_to") or []
    props = (step.get("params_schema") or {}).get("properties") or {}
    unknown_p = [k for k in (params or {}) if k not in props]
    if unknown_p:
        raise BuildError(f"Paramètre(s) inconnu(s) pour « {step['label']} » : {', '.join(unknown_p)} "
                         f"(possibles : {', '.join(props) or 'aucun'}).")
    if columns:
        unknown = [c for c in columns if c not in cols]
        if unknown:
            raise BuildError(f"Colonne(s) absente(s) du dataset : {', '.join(unknown)} (colonnes : {', '.join(cols)}).")
        if target in columns:
            raise BuildError(f"La cible « {target} » ne peut être ni transformée ni supprimée.")
        wrong = [c for c in columns if applies and cols[c]["dtype"] not in applies]
        if wrong:
            raise BuildError(f"« {step['label']} » s'applique aux types {', '.join(applies)} ; incompatible : "
                             + ", ".join(f"{c} ({cols[c]['dtype']})" for c in wrong))
    else:
        ids = set(contracts.id_columns(schema))
        columns = [c["name"] for c in schema if c["name"] != target and c["name"] not in ids
                   and (not applies or c["dtype"] in applies)]
        if not columns:
            raise BuildError(f"Aucune colonne de type {', '.join(applies)} à laquelle appliquer « {step['label']} ».")
    preps = nodes_of(spec, "data.preprocess")
    if preps:
        prep = preps[0]
    else:  # insert split → preprocess → (every train node's spec input)
        split = nodes_of(spec, "data.split")
        if not split:
            raise BuildError("Le workflow n'a pas de nœud data.split auquel rattacher le prétraitement.")
        prep = _node(spec, "data.preprocess", {"steps": []})
        _edge(spec, split[0]["id"], "split", prep["id"], "split")
        for t in nodes_of(spec, "train.model") + nodes_of(spec, "train.tune"):
            spec["edges"] = [e for e in spec["edges"] if not (e["to"]["node"] == t["id"] and e["to"]["port"] == "spec")]
            _edge(spec, prep["id"], "spec", t["id"], "spec")
    steps = prep["params"].setdefault("steps", [])
    existing = next((s for s in steps if s.get("type") == step_type), None)
    if existing:
        new = [c for c in columns if c not in (existing.get("columns") or [])]
        if not new and not params:
            raise BuildError(f"L'étape « {step['label']} » couvre déjà {', '.join(columns)}.")
        existing["columns"] = (existing.get("columns") or []) + new
        if params:
            existing["params"] = {**(existing.get("params") or {}), **params}
    else:
        steps.append({"type": step_type, "columns": columns, **({"params": params} if params else {})})
    ensure_valid(spec)
    return spec, f"Étape « {step['label']} » sur {', '.join(columns)} (nœud {prep['id']})"


def add_training_model(spec: Dict[str, Any], model_id: str) -> Tuple[Dict[str, Any], str]:
    spec = copy.deepcopy(spec)
    task = task_of(spec)
    if model_id not in contracts.MODEL_BY_ID:
        raise BuildError(f"Modèle inconnu « {model_id} ».")
    if model_id not in models_for(task):
        raise BuildError(f"« {model_id} » ne convient pas à {contracts.pipeline_type(task)['label']} "
                         f"(possibles : {', '.join(models_for(task))}).")
    if any(n["params"].get("model_id") == model_id for n in nodes_of(spec, "train.model")):
        raise BuildError(f"Le modèle « {model_id} » est déjà dans le workflow.")
    split, prep = nodes_of(spec, "data.split"), nodes_of(spec, "data.preprocess")
    if not split or not prep:
        raise BuildError("Le workflow doit contenir data.split et data.preprocess avant d'ajouter un modèle.")
    metric = objective_metric(spec)
    t = _node(spec, "train.model", {"model_id": model_id, "params": model_defaults(model_id), "primary_metric": metric, "seed": 42},
              row=len(nodes_of(spec, "train.model")))
    _edge(spec, split[0]["id"], "split", t["id"], "split")
    _edge(spec, prep[0]["id"], "spec", t["id"], "spec")
    cmp_ = nodes_of(spec, "eval.compare")
    if cmp_:
        _edge(spec, t["id"], "run", cmp_[0]["id"], "runs")
    ensure_valid(spec)
    label = contracts.MODEL_BY_ID[model_id].get("label", model_id)
    return spec, f"Modèle « {label} » (nœud {t['id']}, métrique {metric})" + (f", relié à {cmp_[0]['id']}" if cmp_ else "")


def add_tuning(spec: Dict[str, Any], train_node_id: str, budget: Dict[str, int]) -> Dict[str, Any]:
    """train.tune of the model of `train_node_id`, fed like it (same split and preprocessing), joined to eval.compare."""
    spec = copy.deepcopy(spec)
    src = find(spec, train_node_id)
    if src["type"] != "train.model":
        raise BuildError(f"{train_node_id} n'est pas un nœud train.model.")
    t = _node(spec, "train.tune", {"model_id": src["params"]["model_id"], "primary_metric": objective_metric(spec),
                                   "seed": src["params"].get("seed", 42), "budget": budget, "search_space": {}},
              row=len(nodes_of(spec, "train.model")))
    for e in [e for e in spec["edges"] if e["to"]["node"] == train_node_id]:
        _edge(spec, e["from"]["node"], e["from"]["port"], t["id"], e["to"]["port"])
    cmp_ = nodes_of(spec, "eval.compare")
    if cmp_:
        _edge(spec, t["id"], "run", cmp_[0]["id"], "runs")
    ensure_valid(spec)
    return spec


def connect_nodes(spec: Dict[str, Any], src: str, sport: str, dst: str, dport: str) -> Tuple[Dict[str, Any], str]:
    spec = copy.deepcopy(spec)
    a, b = find(spec, src), find(spec, dst)
    op, ip = out_ports(a["type"]).get(sport), in_ports(b["type"]).get(dport)
    if not op:
        raise BuildError(f"{src} ({a['type']}) n'a pas de sortie « {sport} » (sorties : {', '.join(out_ports(a['type']))}).")
    if not ip:
        raise BuildError(f"{dst} ({b['type']}) n'a pas d'entrée « {dport} » (entrées : {', '.join(in_ports(b['type'])) or 'aucune'}).")
    if op["type"] != ip["type"]:
        raise BuildError(f"Types incompatibles : {src}.{sport} produit {op['type']}, {dst}.{dport} attend {ip['type']}.")
    if any(e["from"] == {"node": src, "port": sport} and e["to"] == {"node": dst, "port": dport} for e in spec["edges"]):
        raise BuildError("Ce lien existe déjà.")
    if not ip.get("multiple") and any(e["to"] == {"node": dst, "port": dport} for e in spec["edges"]):
        raise BuildError(f"L'entrée {dst}.{dport} est déjà connectée et n'accepte qu'un lien.")
    e = _edge(spec, src, sport, dst, dport)
    ensure_valid(spec)
    return spec, f"Lien {e['id']} : {src}.{sport} → {dst}.{dport} ({op['type']})"


def add_custom_node(spec: Dict[str, Any], node_t: str, params: Dict[str, Any],
                    inputs: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, Any], str]:
    """Adds an admin component (custom.*) and wires each input port to `inputs[port]` ("n3.port") or, by default,
    to the last node that has an output of the same type."""
    spec = copy.deepcopy(spec)
    nt = node_type(node_t)
    props = (nt.get("params_schema") or {}).get("properties") or {}
    unknown = [k for k in params if k not in props]
    if unknown:
        raise BuildError(f"Paramètre(s) inconnu(s) pour « {nt['label']} » : {', '.join(unknown)} (possibles : {', '.join(props) or 'aucun'}).")
    full = {k: s["default"] for k, s in props.items() if "default" in s}
    full.update(params)
    existing = list(spec["nodes"])
    n = _node(spec, node_t, full, row=len(nodes_of(spec, node_t)) + 2)
    wired = []
    for p in nt.get("input_ports") or []:
        ref = (inputs or {}).get(p["name"])
        if ref:
            src, _, sport = ref.partition(".")
            a = find(spec, src)
            if out_ports(a["type"]).get(sport, {}).get("type") != p["type"]:
                raise BuildError(f"{ref} ne produit pas le type {p['type']} attendu par l'entrée {p['name']}.")
        else:
            cand = [(m, op) for m in reversed(existing) if m["type"] in contracts.NODE_TYPE_BY_ID
                    for op in out_ports(m["type"]).values() if op["type"] == p["type"]]
            if not cand:
                raise BuildError(f"Aucun nœud du workflow ne fournit le type {p['type']} pour l'entrée {p['name']}.")
            src, sport = cand[0][0]["id"], cand[0][1]["name"]
        _edge(spec, src, sport, n["id"], p["name"])
        wired.append(f"{src}.{sport} → {p['name']}")
    ensure_valid(spec)
    return spec, f"Composant « {nt['label']} » (nœud {n['id']})" + (f", entrées : {', '.join(wired)}" if wired else "")
