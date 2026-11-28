"""Structure layer (V1-V11): line-by-line port of packages/contracts/src/validator.ts and jsonschema.ts,
so the backend rejects exactly what the web client rejects.
"""
from typing import Any, Dict, List, Optional, Set

from .contracts import contracts

MAX_NODES = 40  # same as MAX_NODES in packages/contracts/src/catalog.ts


def _err(code: str, message: str, **extra: Any) -> Dict[str, Any]:
    return {"code": code, "severity": "error", "message": message, **extra}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def schema_issues(value: Any, schema: Dict[str, Any], path: str = "") -> List[Dict[str, str]]:
    """JSON Schema subset: type, required, enum, minimum, maximum, minLength, properties, items."""
    out: List[Dict[str, str]] = []
    t = schema.get("type")
    if value is None or value == "":
        return out
    if t in ("integer", "number"):
        if not _is_number(value) or value != value:  # NaN
            return [{"path": path, "message": "Nombre attendu."}]
        if t == "integer" and not float(value).is_integer():
            out.append({"path": path, "message": "Entier attendu."})
        if "minimum" in schema and value < schema["minimum"]:
            out.append({"path": path, "message": f"Doit être ≥ {schema['minimum']}."})
        if "maximum" in schema and value > schema["maximum"]:
            out.append({"path": path, "message": f"Doit être ≤ {schema['maximum']}."})
    elif t == "string":
        if not isinstance(value, str):
            return [{"path": path, "message": "Texte attendu."}]
        if "minLength" in schema and len(value) < schema["minLength"]:
            out.append({"path": path, "message": f"Au moins {schema['minLength']} caractère(s)."})
    elif t == "boolean":
        if not isinstance(value, bool):
            return [{"path": path, "message": "Booléen attendu."}]
    elif t == "array":
        if not isinstance(value, list):
            return [{"path": path, "message": "Liste attendue."}]
        if schema.get("items"):
            for i, v in enumerate(value):
                out += schema_issues(v, schema["items"], f"{path}[{i}]")
    elif t == "object":
        if not isinstance(value, dict):
            return [{"path": path, "message": "Objet attendu."}]
        for r in schema.get("required", []):
            if value.get(r) in (None, ""):
                out.append({"path": f"{path}.{r}" if path else r, "message": "Champ requis."})
        for k, s in (schema.get("properties") or {}).items():
            if k in value:
                out += schema_issues(value[k], s, f"{path}.{k}" if path else k)
    if "enum" in schema and value not in schema["enum"]:
        out.append({"path": path, "message": f"Valeur hors énumération ({', '.join(map(str, schema['enum']))})."})
    return out


def structure_issues(spec: Dict[str, Any], catalog: Dict[str, Dict[str, Any]],
                     caps: Optional[Dict[str, int]] = None) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    spec_nodes = spec.get("nodes", [])
    nodes = {n["id"]: n for n in spec_nodes}
    # V9 — known types
    for n in spec_nodes:
        if n.get("type") not in catalog:
            issues.append(_err("V9", f"Type de nœud inconnu « {n.get('type')} » dans le catalogue {spec.get('catalog_version')}.", node_id=n["id"]))
    if not contracts.is_compatible_catalog(spec.get("catalog_version", "")):
        issues.append(_err("V9", f"Version de catalogue {spec.get('catalog_version')} incompatible (courante : {contracts.CATALOG_VERSION})."))
    if issues:
        return issues

    def T(nid: str) -> Dict[str, Any]:
        return catalog[nodes[nid]["type"]]

    # V10 — limits
    if sum(1 for n in spec_nodes if n["type"] == "data.dataset") > 1:
        issues.append(_err("V10", "Un seul nœud data.dataset est autorisé par workflow (MVP)."))
    if len(spec_nodes) > MAX_NODES:
        issues.append(_err("V10", f"Maximum {MAX_NODES} nœuds (actuellement {len(spec_nodes)})."))
    if caps:
        for n in (x for x in spec_nodes if x["type"] == "train.tune"):
            b = (n.get("params") or {}).get("budget") or {}
            for k in ("trials", "max_minutes"):
                if _is_number(b.get(k)) and b[k] > caps[k]:
                    unit = "essais" if k == "trials" else "min"
                    issues.append(_err("V10", f"Budget de tuning : {b[k]} {unit} > plafond {caps[k]}.", node_id=n["id"], path=f"budget.{k}"))

    # V2 — ports, types, cardinality
    incoming: Dict[str, Dict[str, List[str]]] = {nid: {} for nid in nodes}
    adj: Dict[str, List[str]] = {nid: [] for nid in nodes}
    for e in spec.get("edges", []):
        src, dst = e["from"], e["to"]
        if src["node"] not in nodes or dst["node"] not in nodes:
            issues.append(_err("V2", f"Arête {e['id']} : nœud inexistant."))
            continue
        fp = next((p for p in T(src["node"])["output_ports"] if p["name"] == src["port"]), None)
        tp = next((p for p in T(dst["node"])["input_ports"] if p["name"] == dst["port"]), None)
        if not fp or not tp:
            issues.append(_err("V2", f"Arête {e['id']} : port inexistant.", node_id=dst["node"]))
            continue
        if fp["type"] != tp["type"]:
            issues.append(_err("V2", f"Arête {e['id']} : types incompatibles ({fp['type']} → {tp['type']}).",
                               node_id=dst["node"], hint="Reliez des ports de même type."))
            continue
        incoming[dst["node"]].setdefault(dst["port"], []).append(src["node"])
        adj[src["node"]].append(dst["node"])
    for nid, ports in incoming.items():
        for pname, srcs in ports.items():
            pdef = next(p for p in T(nid)["input_ports"] if p["name"] == pname)
            if len(srcs) > 1 and not pdef.get("multiple"):
                issues.append(_err("V2", f"Le port {pname} de {nid} n'accepte qu'une seule arête entrante.", node_id=nid))

    # V1 — cycle (iterative DFS, white/grey/black)
    color = {nid: 0 for nid in nodes}
    for start in nodes:
        if color[start]:
            continue
        color[start] = 1
        stack = [(start, iter(adj[start]))]
        while stack:
            u, it = stack[-1]
            v = next(it, None)
            if v is None:
                color[u] = 2
                stack.pop()
            elif color[v] == 1:
                issues.append(_err("V1", "Le graphe contient un cycle.", hint="Un workflow doit être acyclique (DAG)."))
                return issues
            elif color[v] == 0:
                color[v] = 1
                stack.append((v, iter(adj[v])))

    # V3 — required inputs
    for n in spec_nodes:
        for p in T(n["id"])["input_ports"]:
            if not incoming[n["id"]].get(p["name"]):
                issues.append(_err("V3", f"Entrée « {p['name']} » non connectée.", node_id=n["id"], hint=f"Connectez une sortie {p['type']}."))
    # V4 — params vs JSON Schema
    for n in spec_nodes:
        for i in schema_issues(n.get("params") or {}, T(n["id"])["params_schema"]):
            issues.append(_err("V4", f"{i['path'] or 'params'} : {i['message']}", node_id=n["id"], path=i["path"]))
    issues += contracts.pipeline_type_issues(spec)  # V11
    if any(i["code"] == "V3" for i in issues):
        return issues

    parents: Dict[str, Set[str]] = {nid: set() for nid in nodes}
    for u, vs in adj.items():
        for v in vs:
            parents[v].add(u)

    def ancestors(nid: str) -> Set[str]:
        seen: Set[str] = set()
        todo = list(parents[nid])
        while todo:
            p = todo.pop()
            if p not in seen:
                seen.add(p)
                todo += parents[p]
        return seen

    def split_of(nid: str) -> Optional[str]:
        if nodes[nid]["type"] == "data.split":
            return nid
        has_split = any(p["name"] == "split" for p in T(nid)["input_ports"])
        return split_of(incoming[nid]["split"][0]) if has_split else None

    # V5 — common split lineage
    train_lineages: Set[Optional[str]] = set()
    for n in (x for x in spec_nodes if x["type"] in ("train.model", "train.tune")):
        s1, s2 = split_of(incoming[n["id"]]["split"][0]), split_of(incoming[n["id"]]["spec"][0])
        if s1 != s2:
            issues.append(_err("V5", "Le split et le prétraitement viennent de lignées différentes.", node_id=n["id"],
                               hint="Reliez un prétraitement construit sur le même split."))
        if s1:
            train_lineages.add(s1)
    if len(train_lineages) > 1:
        issues.append(_err("V5", "Les nœuds train.* utilisent plusieurs splits : un graphe cohérent n'en partage qu'un."))

    # V6 — compared runs share split / primary metric / protocol
    def protocol(nid: str) -> str:
        n = nodes[nid]
        if n["type"] in ("train.model", "train.tune"):
            return f"{split_of(incoming[nid]['split'][0])}|{(n.get('params') or {}).get('primary_metric')}"
        if n["type"] == "eval.final_test":
            return protocol(incoming[nid]["run"][0])
        return "x"

    for n in (x for x in spec_nodes if x["type"] == "eval.compare"):
        if len({protocol(r) for r in incoming[n["id"]].get("runs", [])}) > 1:
            issues.append(_err("V6", "Les runs comparés ne partagent pas split / métrique principale / protocole.", node_id=n["id"],
                               hint="Alignez primary_metric et le split des nœuds train.*."))
    # V7 — final_test downstream of a compare; V8 — register downstream of a final_test
    for n in spec_nodes:
        anc_types = {nodes[a]["type"] for a in ancestors(n["id"])}
        if n["type"] == "eval.final_test" and "eval.compare" not in anc_types:
            issues.append(_err("V7", "eval.final_test doit être en aval d'un eval.compare.", node_id=n["id"],
                               hint="Sélectionnez d'abord sur la validation, testez ensuite."))
        if n["type"] == "model.register" and "eval.final_test" not in anc_types:
            issues.append(_err("V8", "model.register doit être en aval d'un eval.final_test.", node_id=n["id"]))
    return issues
