"""Workflow executor: runs a version's DAG in topological order through the E1/E2 adapters.

State lives in the executions table (node_runs + an append-only events list used by SSE), so a client can
follow and resume progress from any process. Writes to an execution go through one lock: the cancel endpoint
and the executor thread never overwrite each other.
"""
import hashlib
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from . import adapters
from .adapters import AdapterError

logger = logging.getLogger(__name__)

POLL_INTERVAL = float(os.getenv("E4_POLL_INTERVAL", "2"))  # v2 doc: job status read every 2 s
TERMINAL = {"succeeded", "failed", "cancelled"}
_LOCK = threading.RLock()


class AlreadyFinished(Exception):
    pass


def spec_target(spec: Dict[str, Any]) -> Optional[str]:
    """Target column: the split's, the one E1 and E2 use. metadata.target stays empty in a workflow built block by block."""
    split = next((n for n in spec.get("nodes") or [] if n.get("type") == "data.split"), {})
    return (split.get("params") or {}).get("target") or (spec.get("metadata") or {}).get("target")


def topo_order(spec: Dict[str, Any]) -> List[str]:
    ids = [n["id"] for n in spec["nodes"]]
    indeg = {i: 0 for i in ids}
    for e in spec["edges"]:
        indeg[e["to"]["node"]] += 1
    order, ready = [], [i for i in ids if indeg[i] == 0]
    while ready:
        u = ready.pop(0)
        order.append(u)
        for e in spec["edges"]:
            if e["from"]["node"] == u:
                indeg[e["to"]["node"]] -= 1
                if indeg[e["to"]["node"]] == 0:
                    ready.append(e["to"]["node"])
    return order


def node_keys(spec: Dict[str, Any]) -> Dict[str, str]:
    """Content key of each node: its type, params and the keys of its inputs (same key = same result)."""
    nodes = {n["id"]: n for n in spec["nodes"]}
    keys: Dict[str, str] = {}
    for nid in topo_order(spec):
        n = nodes[nid]
        ins = sorted((e["to"]["port"], e["from"]["port"], keys[e["from"]["node"]]) for e in spec["edges"] if e["to"]["node"] == nid)
        raw = json.dumps({"type": n["type"], "type_version": n.get("type_version"), "params": n.get("params") or {}, "inputs": ins},
                         sort_keys=True)
        keys[nid] = hashlib.sha256(raw.encode()).hexdigest()
    return keys


def _exceeded(usage: Dict[str, Any], limits: Dict[str, Any]) -> Optional[str]:
    checks = (("trials", "trials", "essais"), ("max_minutes", "minutes", "minutes"))
    for limit_key, usage_key, label in checks:
        if limits.get(limit_key) is not None and (usage.get(usage_key) or 0) > limits[limit_key]:
            return f"{usage.get(usage_key)} {label} > {limits[limit_key]} approuvés"
    return None


class Executor:
    def __init__(self, store, now: Callable[[], str]) -> None:
        self.store, self.now = store, now

    # ---------------------------------------------------------------- state
    def _mutate(self, exec_id: str, fn: Callable[[Dict[str, Any]], Any]) -> Any:
        with _LOCK:
            e = self.store[exec_id]
            res = fn(e)
            if res is not False:
                self.store[exec_id] = e
            return res

    def _emit(self, e: Dict[str, Any], type_: str, **payload: Any) -> None:
        e["events"].append({"id": len(e["events"]) + 1, "type": type_, "execution_id": e["id"], "ts": self.now(), **payload})

    def _set_node(self, exec_id: str, node_id: str, **fields: Any) -> bool:
        """Updates a node run and emits node_status on a status change. False once the execution is finished."""
        def f(e: Dict[str, Any]) -> bool:
            if e["status"] in TERMINAL:
                return False
            run = next(r for r in e["node_runs"] if r["node_id"] == node_id)
            changed = "status" in fields and fields["status"] != run["status"]
            run.update(fields)
            if changed:
                self._emit(e, "node_status", node_id=node_id, status=run["status"], cached=run["cached"], error=run.get("error"))
            return True
        return self._mutate(exec_id, f)

    # ---------------------------------------------------------------- public API
    def start(self, exec_id: str, spec: Dict[str, Any], limits: Dict[str, Any], reusable: Dict[str, Dict[str, Any]]) -> None:
        threading.Thread(target=self._run, args=(exec_id, spec, limits, reusable), daemon=True, name=f"exec-{exec_id}").start()

    def cancel(self, exec_id: str) -> Dict[str, Any]:
        """Idempotent: cancelling a cancelled execution changes nothing. Raises AlreadyFinished otherwise."""
        jobs: List[Dict[str, Any]] = []

        def f(e: Dict[str, Any]) -> Any:
            if e["status"] == "cancelled":
                return False
            if e["status"] in TERMINAL:
                raise AlreadyFinished()
            now = self.now()
            e["status"], e["finished_at"] = "cancelled", now
            for r in e["node_runs"]:
                if r["status"] in ("running", "pending", "queued"):
                    if r["status"] == "running" and r.get("job"):
                        jobs.append(r["job"])
                    r["status"] = "cancelled" if r["status"] == "running" else "skipped"
                    r["finished_at"] = now
                    self._emit(e, "node_status", node_id=r["node_id"], status=r["status"], cached=r["cached"], error=None)
            self._emit(e, "execution_status", status="cancelled")
            return True

        self._mutate(exec_id, f)
        for job in jobs:
            adapters.cancel(job)
        return self.store[exec_id]

    def recover(self) -> None:
        """Executions cut by a restart cannot resume their threads: mark them failed with a clear reason."""
        # shortcut: no resume after a restart; re-run with reuse_from_execution_id to keep finished nodes.
        for e in self.store.values():
            if e["status"] in TERMINAL:
                continue

            def f(doc: Dict[str, Any]) -> bool:
                now = self.now()
                for r in doc["node_runs"]:
                    if r["status"] not in ("succeeded", "failed", "cancelled", "skipped"):
                        r["status"], r["finished_at"] = ("failed" if r["status"] == "running" else "skipped"), now
                        r["error"] = {"code": "EXECUTOR_RESTARTED", "message": "Le service a redémarré pendant l'exécution.", "diagnostic": ""}
                        self._emit(doc, "node_status", node_id=r["node_id"], status=r["status"], cached=False, error=r["error"])
                doc["status"], doc["finished_at"] = "failed", now
                self._emit(doc, "execution_status", status="failed")
                return True
            self._mutate(e["id"], f)

    # ---------------------------------------------------------------- engine
    def _run(self, exec_id: str, spec: Dict[str, Any], limits: Dict[str, Any], reusable: Dict[str, Dict[str, Any]]) -> None:
        try:
            self._execute(exec_id, spec, limits, reusable)
        except Exception:  # an engine bug must not leave the execution "running" forever
            logger.exception("Executor crashed on %s", exec_id)
            self._finish(exec_id, force_failed=True)

    def _execute(self, exec_id: str, spec: Dict[str, Any], limits: Dict[str, Any], reusable: Dict[str, Dict[str, Any]]) -> None:
        def start_exec(e: Dict[str, Any]) -> bool:
            if e["status"] == "cancelled":
                return False
            e["status"] = "running"
            self._emit(e, "execution_status", status="running")
            return True
        if not self._mutate(exec_id, start_exec):
            return
        nodes, keys = {n["id"]: n for n in spec["nodes"]}, node_keys(spec)
        meta = spec.get("metadata") or {}
        ctx = {
            "project_id": self.store[exec_id].get("project_id"),
            "workflow_version_id": self.store[exec_id].get("workflow_version_id"),
            "task": meta.get("task"),
            "target": spec_target(spec),
            "components": self.store[exec_id].get("component_snapshots") or {},  # code frozen with the version
        }
        for nid in topo_order(spec):
            e = self.store[exec_id]
            if e["status"] in TERMINAL:
                return
            runs = {r["node_id"]: r for r in e["node_runs"]}
            node, ins = nodes[nid], [ed for ed in spec["edges"] if ed["to"]["node"] == nid]
            ok = [ed for ed in ins if runs[ed["from"]["node"]]["status"] == "succeeded"]
            # A node is ready when all its inputs succeeded (eval.compare: at least min_succeeded of them).
            need = (node.get("params") or {}).get("min_succeeded", 1) if node["type"] == "eval.compare" else len(ins)
            if len(ok) < need:
                self._set_node(exec_id, nid, status="skipped", finished_at=self.now(),
                               error={"code": "UPSTREAM_NOT_SUCCEEDED", "message": "Une entrée amont n'a pas réussi : nœud ignoré.", "diagnostic": ""})
                continue
            inputs: Dict[str, List[str]] = {}
            for ed in ok:
                ref = next((x["ref"] for x in runs[ed["from"]["node"]]["result_refs"] if x["port"] == ed["from"]["port"]), None)
                inputs.setdefault(ed["to"]["port"], []).append(ref)
            prev = reusable.get(keys[nid])
            if prev:
                now = self.now()
                self._set_node(exec_id, nid, status="succeeded", cached=True, progress=1.0, result_refs=prev["result_refs"],
                               job_ref=prev.get("job_ref"), started_at=now, finished_at=now)
                continue
            self._run_node(exec_id, node, inputs, limits, ctx)
        self._finish(exec_id)

    def _run_node(self, exec_id: str, node: Dict[str, Any], inputs: Dict[str, List[str]], limits: Dict[str, Any],
                  ctx: Optional[Dict[str, Any]] = None) -> None:
        nid = node["id"]
        if not self._set_node(exec_id, nid, status="running", started_at=self.now(), progress=0.0):
            return
        try:
            res = adapters.start(node, inputs, {"execution_id": exec_id, "node_id": nid, "attempt": 1}, ctx)
            if "job" in res:
                if not self._set_node(exec_id, nid, job_ref=res["job"]["id"], job=res["job"]):
                    adapters.cancel(res["job"])  # cancelled while the job was being created
                    return
                node_limits = {**limits, **((node.get("params") or {}).get("budget") or {})}
                outputs = self._follow(exec_id, nid, res["job"], node_limits)
            else:
                outputs = res["outputs"]
        except AdapterError as err:
            self._set_node(exec_id, nid, status="failed", finished_at=self.now(), error=err.as_dict())
            return
        except (KeyError, TypeError, ValueError) as err:  # upstream answered in a shape we did not expect: fail this node, not the run
            logger.exception("Unexpected upstream response for node %s", nid)
            self._set_node(exec_id, nid, status="failed", finished_at=self.now(),
                           error={"code": "UPSTREAM_BAD_RESPONSE", "message": f"Réponse inattendue du service amont ({type(err).__name__}: {err}).", "diagnostic": ""})
            return
        if outputs is not None:
            self._set_node(exec_id, nid, status="succeeded", progress=1.0, finished_at=self.now(),
                           result_refs=[{"port": k, "ref": str(v)} for k, v in outputs.items()])

    def _follow(self, exec_id: str, nid: str, job: Dict[str, Any], limits: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        while True:
            time.sleep(POLL_INTERVAL)
            if self.store[exec_id]["status"] in TERMINAL:
                return None  # cancelled: the cancel endpoint already asked E2 to stop the job
            st = adapters.poll(job)
            over = _exceeded(st["usage"], limits)
            if over:
                adapters.cancel(job)
                raise AdapterError("BUDGET_EXCEEDED", f"Budget dépassé ({over}) : nœud arrêté.", json.dumps(st["usage"]))
            if st["status"] == "succeeded":
                return st["outputs"]
            if st["status"] in ("failed", "cancelled"):
                err = st["error"]
                raise AdapterError(str(err.get("code") or "JOB_FAILED"), str(err.get("message") or f"Le job {job['id']} a échoué."),
                                   str(err.get("diagnostic") or ""))
            if not self._set_node(exec_id, nid, progress=st["progress"]):
                return None

    def _finish(self, exec_id: str, force_failed: bool = False) -> None:
        def f(e: Dict[str, Any]) -> bool:
            if e["status"] in TERMINAL:
                return False
            all_ok = all(r["status"] == "succeeded" for r in e["node_runs"])
            e["status"] = "succeeded" if all_ok and not force_failed else "failed"
            e["finished_at"] = self.now()
            self._emit(e, "execution_status", status=e["status"])
            return True
        self._mutate(exec_id, f)
