"""Shared governance policy (packages/policy): operation classes L0–L3 × modes auto/guided/expert.

Pure functions, no I/O. Owned by E3, applied by E4 (the only enforcement point for executions) and
read by E3 (its own tool gate and the approvals it announces). The display text of the matrix must stay
identical to packages/contracts/policy.json (checked by packages/policy/tests).
"""
import datetime
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

POLICY_VERSION = "1.0.0"
CLASSES = ("L0", "L1", "L2", "L3")
MODES = ("auto", "guided", "expert")
# Same caps as E2 GET /training/resources (budget_caps).
BUDGET_CAPS = {"trials": 100, "max_minutes": 60, "models": 10}

MATRIX: Dict[str, Dict[str, str]] = {
    "L0": {"auto": "libre", "guided": "libre", "expert": "libre"},
    "L1": {"auto": "libre, journalisé", "guided": "libre, journalisé", "expert": "libre (clic utilisateur)"},
    "L2": {"auto": "une approbation de plan avec budget (essais, durée, nombre de modèles), de portée lignée",
           "guided": "une approbation par étape d'exécution (entraînement, tuning, enregistrement)",
           "expert": "clic explicite de l'utilisateur = approbation implicite journalisée ; l'IA propose et explique seulement"},
    "L3": {"auto": "approbation explicite individuelle", "guided": "approbation explicite individuelle",
           "expert": "approbation explicite individuelle"},
}


# ---- What the assistant (E3) may do itself ----------------------------------------------------------

@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


def assistant_may(op_class: str, mode: str) -> Decision:
    """L0/L1 allowed in every mode (logged); L2/L3 never run by the assistant: approved execution in E4."""
    if mode not in MODES:
        return Decision(False, f"Mode inconnu « {mode} ».")
    if op_class == "L0":
        return Decision(True, "Lecture : libre dans tous les modes.")
    if op_class == "L1":
        return Decision(True, f"Calcul léger ou brouillon de workflow : autorisé et journalisé (mode {mode}).")
    if op_class == "L2":
        return Decision(False, "Opération coûteuse (L2) : exécution approuvée dans E4 requise, jamais lancée par l'assistant.")
    if op_class == "L3":
        return Decision(False, "Action engageante (L3) : approbation individuelle explicite dans E4 requise.")
    return Decision(False, f"Classe d'opération inconnue « {op_class} ».")


# Auto mode (WP09): the assistant may *request* that E4 runs an approved version. E4 stays the only place
# that executes and checks approvals (D2); these caps bound how often the assistant may ask.
AUTO_RUN_CAPS = {"per_turn": 1, "per_day": 5}
# Default budget of a tuning step the assistant adds (within BUDGET_CAPS; E4 checks it against the plan approval).
AUTO_TUNE_BUDGET = {"trials": 20, "max_minutes": 10}
AUTO_PORTFOLIO_SIZE = 3


def assistant_may_request_execution(mode: str, runs_this_turn: int, runs_today: int) -> Decision:
    if mode != "auto":
        return Decision(False, f"Mode {mode} : l'assistant ne demande pas d'exécution ; lancez-la depuis le Studio "
                               "(seul le mode Auto le permet, et E4 vérifie toujours les approbations).")
    if runs_this_turn >= AUTO_RUN_CAPS["per_turn"]:
        return Decision(False, f"Budget atteint : au plus {AUTO_RUN_CAPS['per_turn']} exécution demandée par tour.")
    if runs_today >= AUTO_RUN_CAPS["per_day"]:
        return Decision(False, f"Budget atteint : au plus {AUTO_RUN_CAPS['per_day']} exécutions demandées par "
                               "l'assistant en 24 h pour ce projet ; lancez les suivantes depuis le Studio.")
    return Decision(True, "Mode Auto : demande d'exécution transmise à E4, qui applique les approbations requises.")


# ---- Approvals a workflow version needs before E4 runs it --------------------------------------------

def class_of(node_type: str, catalog: Dict[str, Dict[str, Any]]) -> str:
    return catalog.get(node_type, {}).get("operation_class", "L0")


def requirements(spec: Dict[str, Any], mode: str, catalog: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    nodes = spec.get("nodes", [])

    def ids(c: str) -> List[str]:
        return [n["id"] for n in nodes if class_of(n.get("type", ""), catalog) == c]

    out: List[Dict[str, Any]] = []
    l2, l3 = ids("L2"), ids("L3")
    if l2:
        if mode == "auto":
            out.append({"operation_class": "L2", "node_ids": l2, "individual": False, "kind": "plan"})
        elif mode == "guided":
            out += [{"operation_class": "L2", "node_ids": [i], "individual": True, "kind": "step"} for i in l2]
        else:  # expert: the user's click is the (journaled) approval
            out.append({"operation_class": "L2", "node_ids": l2, "individual": False, "kind": "click"})
    out += [{"operation_class": "L3", "node_ids": [i], "individual": True, "kind": "individual"} for i in l3]
    return out


def budget_needs(spec: Dict[str, Any]) -> Dict[str, int]:
    nodes = spec.get("nodes", [])
    tune = [n for n in nodes if n.get("type") == "train.tune"]

    def budget(n: Dict[str, Any], k: str) -> int:
        return int(((n.get("params") or {}).get("budget") or {}).get(k, 0) or 0)

    return {
        "trials": sum(budget(n, "trials") for n in tune),
        "max_minutes": sum(budget(n, "max_minutes") for n in tune),
        "models": len([n for n in nodes if str(n.get("type", "")).startswith("train.")]),
    }


def within_budget(need: Dict[str, int], b: Optional[Dict[str, int]]) -> bool:
    return bool(b) and all(need[k] <= b.get(k, 0) for k in ("trials", "max_minutes", "models"))


def parse_ts(s: str) -> datetime.datetime:
    dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=datetime.timezone.utc)


def is_live(a: Dict[str, Any], now: Optional[datetime.datetime] = None) -> bool:
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return a.get("status") == "active" and parse_ts(a["expires_at"]) >= now


def satisfies(a: Dict[str, Any], r: Dict[str, Any], content_hash: str, spec: Dict[str, Any],
              in_lineage: Callable[[Dict[str, Any]], bool]) -> bool:
    if not is_live(a):
        return False
    if r["operation_class"] not in a.get("operation_classes", []):
        return False
    if a.get("content_hash") != content_hash:
        # lineage scope only carries over to derived versions, never for L3
        if not (a.get("scope") == "lineage" and r["operation_class"] != "L3" and in_lineage(a)):
            return False
    if r["kind"] == "plan":
        return within_budget(budget_needs(spec), a.get("budget"))
    if r["kind"] in ("step", "individual"):
        node_ids = a.get("node_ids") or []
        return all(i in node_ids for i in r["node_ids"])
    return True


def missing_requirements(spec, mode, approvals, content_hash, in_lineage, catalog) -> List[Dict[str, Any]]:
    return [r for r in requirements(spec, mode, catalog)
            if r["kind"] != "click" and not any(satisfies(a, r, content_hash, spec, in_lineage) for a in approvals)]


def policy_issues(spec, mode, approvals, content_hash, in_lineage, catalog) -> List[Dict[str, Any]]:
    messages = {
        "plan": "Approbation de plan (avec budget) requise pour les étapes coûteuses.",
        "individual": "Approbation individuelle explicite requise (action engageante).",
        "step": "Approbation requise pour cette étape.",
    }
    issues = []
    for r in missing_requirements(spec, mode, approvals, content_hash, in_lineage, catalog):
        issues.append({"code": "P_APPROVAL", "severity": "warning",
                       "node_id": r["node_ids"][0] if len(r["node_ids"]) == 1 else None,
                       "message": messages[r["kind"]],
                       "hint": "Approuvez cette version dans le mode revue avant de lancer l'exécution."})
    if mode == "expert":
        issues.append({"code": "P_EXPERT", "severity": "info",
                       "message": "Mode Expert : le clic « Lancer » vaut approbation des étapes L2 (journalisé)."})
    return issues
