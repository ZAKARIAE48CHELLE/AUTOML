"""HTTP adapters from workflow nodes to the E1/E2 internal endpoints (v2 doc, section « Exécuteur »).

Every call carries the executor's service token; every creation carries execution_ref and
Idempotency-Key = execution_id:node_id:attempt, so a retried call never creates a second job.
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import httpx

from . import admin_catalog

logger = logging.getLogger(__name__)

# shortcut: one static shared token until E1 issues real service tokens (JWT); set E4_SERVICE_TOKEN in prod.
SERVICE_TOKEN = os.getenv("E4_SERVICE_TOKEN", "dev-e4-service-token")
URLS = {"E1": os.getenv("E1_SERVICE_URL", ""), "E2": os.getenv("E2_SERVICE_URL", "")}
SANDBOX_URL = os.getenv("SANDBOX_URL", "")
SANDBOX_TOKEN = os.getenv("SANDBOX_TOKEN", "")
SANDBOX_TIMEOUT_S = float(os.getenv("SANDBOX_TIMEOUT_S", "30"))
# E2 trains inside POST /training/jobs and /tuning/studies (synchronous), so its calls need a long timeout.
TIMEOUTS = {"E2": float(os.getenv("E2_TIMEOUT_S", "300"))}
# Tests swap these for TestClient instances of services/e-mocks.
_clients: Dict[str, httpx.Client] = {}


class AdapterError(Exception):
    def __init__(self, code: str, message: str, diagnostic: str = "") -> None:
        super().__init__(message)
        self.code, self.message, self.diagnostic = code, message, diagnostic

    def as_dict(self) -> Dict[str, str]:
        return {"code": self.code, "message": self.message, "diagnostic": self.diagnostic}


def _client(owner: str) -> httpx.Client:
    if owner not in _clients:
        if not URLS.get(owner):
            raise AdapterError("UPSTREAM_NOT_CONFIGURED", f"{owner}_SERVICE_URL n'est pas défini : impossible d'exécuter ce nœud.")
        _clients[owner] = httpx.Client(base_url=URLS[owner], timeout=TIMEOUTS.get(owner, 10.0))
    return _clients[owner]


def _call(owner: str, method: str, path: str, idem: Optional[str] = None, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {SERVICE_TOKEN}"}
    if idem:
        headers["Idempotency-Key"] = idem
    try:
        r = _client(owner).request(method, path, json=body, headers=headers)
    except httpx.HTTPError as e:
        raise AdapterError("UPSTREAM_UNREACHABLE", f"Service {owner} injoignable.", repr(e)) from e
    if r.status_code >= 400:
        try:
            detail = r.json()
        except ValueError:
            detail = {}
        detail = detail if isinstance(detail, dict) else {}
        raise AdapterError(str(detail.get("code") or f"UPSTREAM_{r.status_code}"),
                           str(detail.get("message") or f"{owner} a répondu {r.status_code} sur {method} {path}."), r.text[:2000])
    try:
        return r.json()
    except ValueError as e:
        raise AdapterError("UPSTREAM_BAD_RESPONSE", f"Réponse illisible de {owner} sur {method} {path}.", r.text[:2000]) from e


def validation_report(owner: str, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    """POST to an upstream validation route (E1 /preprocessing/validate, E2 /training/validate): returns its ValidationReport."""
    return _call(owner, "POST", path, body=body)


def budget_caps() -> Dict[str, int]:
    """E2 GET /training/resources → budget_caps."""
    caps = _call("E2", "GET", "/training/resources").get("budget_caps")
    return caps if isinstance(caps, dict) else {}


def run_metrics(run_id: str) -> Dict[str, Any]:
    """E2 GET /experiments/{run_id}: the validation metrics recorded for a run."""
    return _call("E2", "GET", f"/experiments/{quote(str(run_id), safe='')}")


def set_alias(model_version_id: str, alias: str) -> Dict[str, Any]:
    """E2 PUT /models/registry/{id}/alias: the promotion mechanism."""
    return _call("E2", "PUT", f"/models/registry/{quote(str(model_version_id), safe='')}/alias", body={"alias": alias})


def _job(owner: str, base: str, job_id: str, port: str) -> Dict[str, Any]:
    p = f"{base}/{quote(str(job_id), safe='')}"
    return {"job": {"id": job_id, "owner": owner, "poll": p, "cancel": f"{p}/cancel", "port": port}}


def start(node: Dict[str, Any], inputs: Dict[str, List[str]], ref: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Starts a node. Returns {"outputs": {port: ref}} when done at once, or {"job": {...}} to poll."""
    t, p = node["type"], node.get("params") or {}
    idem = f"{ref['execution_id']}:{ref['node_id']}:{ref['attempt']}"

    def post(owner: str, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        return _call(owner, "POST", path, idem, {**body, "execution_ref": ref})

    def one(port: str) -> str:
        return inputs[port][0]

    if t.startswith("custom."):
        return run_custom(node, inputs, (ctx or {}).get("components"))
    if t == "data.dataset":
        r = _call("E1", "GET", f"/dataset-versions/{quote(str(p['dataset_version_id']), safe='')}")
        return {"outputs": {"dataset": r.get("id") or p["dataset_version_id"]}}
    if t == "data.split":
        r = post("E1", "/splits", {"dataset_version_id": one("dataset"), "split_spec": p})
        return {"outputs": {"split": r.get("split_id") or r["id"]}}
    if t == "data.preprocess":
        # E1 keys specs by dataset version (PreprocessSpecCreate); the node only receives the split, so resolve it.
        split = _call("E1", "GET", f"/splits/{quote(one('split'), safe='')}")
        r = post("E1", "/preprocessing/specs", {"dataset_version_id": split["dataset_version_id"], "spec": {"steps": p.get("steps") or []}})
        return {"outputs": {"spec": r.get("spec_id") or r["id"]}}
    train = {"split_id": one("split") if "split" in inputs else None, "preprocess_spec_id": one("spec") if "spec" in inputs else None,
             "model_id": p.get("model_id"), "primary_metric": p.get("primary_metric"), "seed": p.get("seed"),
             # E2 falls back to its own defaults (project p_churn, classification) when these are missing.
             **{k: v for k, v in (ctx or {}).items() if k in ("project_id", "workflow_version_id", "task", "target", "task_options") and v}}
    if t == "train.model":
        r = post("E2", "/training/jobs", {**train, "params": p.get("params") or {}})
        return _job("E2", "/training/jobs", r.get("job_id") or r["id"], "run")
    if t == "train.tune":
        budget = p.get("budget") or {}
        r = post("E2", "/tuning/studies", {**train, "search_space": p.get("search_space") or {}, "budget": budget,
                                           **{k: budget[b] for k, b in (("n_trials", "trials"), ("max_minutes", "max_minutes")) if b in budget}})
        return _job("E2", "/tuning/studies", r.get("study_id") or r["id"], "run")
    if t == "eval.compare":
        r = post("E2", "/experiments/compare", {"run_ids": inputs.get("runs", []), "min_succeeded": p.get("min_succeeded", 1)})
        # Real E2 returns a Leaderboard (entries ranked best-first, no id); the mock adds leaderboard_id/best_run_id.
        entries = r.get("entries") or []
        best = r.get("best_run_id") or (entries[0]["run_id"] if entries else None)
        if not best:
            raise AdapterError("NOT_ENOUGH_RUNS", "Aucun run à comparer.")
        return {"outputs": {"board": r.get("leaderboard_id") or r.get("protocol_hash"), "best": best}}
    if t == "eval.final_test":
        r = post("E2", f"/experiments/{quote(one('run'), safe='')}/final-evaluation", {})
        return {"outputs": {"run": r.get("run_id") or one("run")}}
    if t == "model.register":
        reg_extra = {k: v for k, v in (ctx or {}).items() if k in ("project_id", "workflow_version_id") and v}
        r = post("E2", "/models/registry", {"run_id": one("run"), "name": p.get("name") or node["id"], **reg_extra})
        return {"outputs": {"version": r.get("model_version_id") or r["id"]}}
    raise AdapterError("NO_ADAPTER", f"Aucun adaptateur pour le type {t}.")


def run_custom(node: Dict[str, Any], inputs: Dict[str, List[str]], snapshots: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Admin-declared component: its code runs in the sandbox-runner container, never in this process.
    Uses the code snapshotted in the workflow version; versions created before snapshots fall back to the live declaration."""
    comp = (snapshots or {}).get(node["type"]) or admin_catalog.component(node["type"])
    if not comp:
        raise AdapterError("COMPONENT_NOT_FOUND", f"Composant {node['type']} absent du service admin (supprimé ?).")
    if "SANDBOX" not in _clients:
        if not SANDBOX_URL:
            raise AdapterError("SANDBOX_NOT_CONFIGURED", "SANDBOX_URL n'est pas défini : impossible d'exécuter un composant personnalisé.")
        _clients["SANDBOX"] = httpx.Client(base_url=SANDBOX_URL, timeout=SANDBOX_TIMEOUT_S + 10)
    try:
        r = _clients["SANDBOX"].post("/run", headers={"Authorization": f"Bearer {SANDBOX_TOKEN}"},
                        json={"code": comp["code"], "inputs": inputs, "params": node.get("params") or {}, "timeout_s": SANDBOX_TIMEOUT_S})
    except httpx.HTTPError as e:
        raise AdapterError("SANDBOX_UNREACHABLE", "Bac à sable injoignable.", repr(e)) from e
    if r.status_code >= 400:
        raise AdapterError("SANDBOX_ERROR", f"Le bac à sable a répondu {r.status_code}.", r.text[:2000])
    res = r.json()
    if res.get("status") != "succeeded":
        raise AdapterError("CUSTOM_FAILED", f"Le composant a échoué : {res.get('error')}", (res.get("stderr") or "")[-2000:])
    outs = res.get("outputs") or {}
    missing = [p["name"] for p in comp["output_ports"] if p["name"] not in outs]
    if missing:
        raise AdapterError("CUSTOM_BAD_OUTPUT", f"run() n'a pas renvoyé les ports de sortie : {', '.join(missing)}.")
    # Port values travel as references (strings), like E1/E2 ids.
    return {"outputs": {p["name"]: v if isinstance(v := outs[p["name"]], str) else json.dumps(v, default=str) for p in comp["output_ports"]}}


def poll(job: Dict[str, Any]) -> Dict[str, Any]:
    r = _call(job["owner"], "GET", job["poll"])
    err = r.get("error") or ({"code": r["error_code"], "message": r.get("message")} if r.get("error_code") else {})  # mock | real E2
    return {"status": r.get("status"), "progress": r.get("progress"), "usage": r.get("usage") or {},
            "outputs": {job["port"]: r.get("run_id")}, "error": err if isinstance(err, dict) else {"message": str(err)}}


def cancel(job: Dict[str, Any]) -> None:
    """Best effort: a failed cancel is logged, the node is marked cancelled anyway."""
    try:
        _call(job["owner"], "POST", job["cancel"], f"cancel:{job['owner']}:{job['id']}", {})
    except AdapterError as e:
        logger.warning("Cancel of %s failed: %s %s", json.dumps(job), e.code, e.message)
