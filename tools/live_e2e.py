"""Live end-to-end check of the whole stack through the API gateway (docker compose up).

Covers the E4 acceptance criteria that need real services: dataset import -> template workflow -> 4-layer validation ->
approval gate (403 then run) -> per-node results -> SSE resume -> cached rerun (final test never recomputed) ->
export bundle integrity -> promotion with an L3 approval (alias really set on E2) -> prediction -> audit journal.

    python tools/live_e2e.py [--base http://localhost:8080] [--csv tools/e1-workbench/data/02_easy_binary_classification.csv]

Exit code 0 only if every check passes.
"""
import argparse
import hashlib
import io
import sys
import time
import zipfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
RESULTS: list = []
BUDGET = {"trials": 10, "max_minutes": 10, "models": 5}


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {detail}" if detail and not ok else ""))
    return bool(ok)


def approve_missing(c: httpx.Client, vid: str, missing: list) -> list:
    ids = []
    for m in missing:
        body = {"workflow_version_id": vid, "operation_classes": [m["operation_class"]], "node_ids": m["node_ids"], "method": "explicit_click"}
        if m["operation_class"] == "L2":
            body["budget"] = BUDGET
        r = c.post("/approvals", json=body)
        check(f"approval {m['operation_class']} {m['node_ids']}", r.status_code == 201, r.text[:200])
        ids.append(r.json()["approval_id"])
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8080")
    ap.add_argument("--csv", default=str(ROOT / "tools/e1-workbench/data/02_easy_binary_classification.csv"))
    ap.add_argument("--target", default="target")
    a = ap.parse_args()
    c = httpx.Client(base_url=a.base, timeout=600)

    for svc in ("e1", "e2", "e3", "e4", "admin"):
        r = c.get(f"/health/{svc}")
        check(f"health {svc}", r.status_code == 200, r.text[:120])

    # ---- E1: auth, project, dataset
    r = c.post("/auth/login", json={"email": "e2e@example.com", "password": "e2e-pass-123"})
    check("E1 login", r.status_code == 200, r.text[:200])
    project = c.post("/projects", json={"name": f"e2e-{int(time.time())}"}).json()["project_id"]
    with open(a.csv, "rb") as f:
        imp = c.post("/datasets", files={"file": (Path(a.csv).name, f, "text/csv")}, data={"project_id": project})
    check("E1 dataset import", imp.status_code == 202, imp.text[:200])
    dsv = imp.json()["version_id"]

    # ---- E4: workflow from template + validation
    r = c.post("/workflows/from-template", json={"template_id": "full_pipeline", "task": "classification", "project_id": project,
                                                  "params": {"dataset_version_id": dsv, "target": a.target}})
    check("E4 workflow from template", r.status_code == 201, r.text[:300])
    wf, vid = r.json()["workflow_id"], r.json()["version_id"]
    check("readiness starts as draft", c.get(f"/workflows/{wf}/versions/{vid}").json()["readiness"] == "draft")
    rep = c.post(f"/workflows/{wf}/versions/{vid}/validate").json()
    errors = [i for lay in rep["layers"] for i in lay["issues"] if i["severity"] == "error"]
    check("4-layer validation has no error", not errors and len(rep["layers"]) == 4, str(errors)[:300])
    check("readiness is validated", c.get(f"/workflows/{wf}/versions/{vid}").json()["readiness"] == "validated")

    # ---- approval gate
    r = c.post("/executions", json={"workflow_version_id": vid, "approval_ids": []})
    check("execution without approval -> 403 APPROVAL_REQUIRED", r.status_code == 403 and r.json().get("code") == "APPROVAL_REQUIRED", r.text[:200])
    approval_ids = approve_missing(c, vid, r.json()["details"]["missing"])
    check("readiness is approved", c.get(f"/workflows/{wf}/versions/{vid}").json()["readiness"] == "approved")

    # ---- execution
    hdr = {"Idempotency-Key": f"e2e-{vid}"}
    r = c.post("/executions", json={"workflow_version_id": vid, "approval_ids": approval_ids}, headers=hdr)
    check("execution accepted (202)", r.status_code == 202, r.text[:200])
    eid = r.json()["execution_id"]
    r2 = c.post("/executions", json={"workflow_version_id": vid, "approval_ids": approval_ids}, headers=hdr)
    check("same Idempotency-Key -> same execution", r2.json().get("execution_id") == eid, r2.text[:200])
    ex = wait(c, eid)
    check("execution succeeded", ex["status"] == "succeeded", str([(n["node_id"], n["status"], n.get("error")) for n in ex["node_runs"]])[:600])
    check("every node has a result", all(n["status"] == "succeeded" and n["result_refs"] for n in ex["node_runs"]),
          str([n["node_id"] for n in ex["node_runs"] if not n["result_refs"]]))

    # ---- SSE resume
    ids = [i for i, _ in sse(c, eid, 0)]
    check("SSE ids strictly increasing", ids == sorted(set(ids)) and len(ids) > 3, str(ids))
    mid = ids[len(ids) // 2]
    check("SSE resume with Last-Event-ID: no loss, no duplicate", [i for i, _ in sse(c, eid, mid)] == [i for i in ids if i > mid])

    # ---- cached rerun (L3 approvals are single-use: ask again for what is missing)
    body = {"workflow_version_id": vid, "approval_ids": approval_ids, "reuse_from_execution_id": eid}
    r = c.post("/executions", json=body)
    if r.status_code == 403:
        body["approval_ids"] = approval_ids + approve_missing(c, vid, r.json()["details"]["missing"])
        r = c.post("/executions", json=body)
    check("rerun accepted", r.status_code == 202, r.text[:200])
    ex2 = wait(c, r.json()["execution_id"])
    check("rerun has a distinct id and succeeded", ex2["id"] != eid and ex2["status"] == "succeeded")
    types = {n["id"]: n["type"] for n in c.get(f"/workflows/{wf}/versions/{vid}").json()["spec"]["nodes"]}  # runs carry node_id only
    cached = {types[n["node_id"]]: n["cached"] for n in ex2["node_runs"]}
    check("unchanged nodes cached, final test not recomputed", cached.get("eval.final_test") is True and cached.get("train.model") is True, str(cached))

    # ---- export
    r = c.post("/exports", json={"execution_id": eid})
    check("export accepted", r.status_code == 202, r.text[:200])
    exp = r.json()["export_id"]
    z = zipfile.ZipFile(io.BytesIO(c.get(f"/exports/{exp}/bundle").content))
    sums = z.read("SHA256SUMS").decode().splitlines()
    files_ok = all(hashlib.sha256(z.read(p)).hexdigest() == h for h, p in (ln.split("  ", 1) for ln in sums))
    man = c.get(f"/exports/{exp}").json()
    check("bundle checksums match and manifest integrity holds",
          files_ok and man["integrity"] == "sha256:" + hashlib.sha256(z.read("SHA256SUMS")).hexdigest())

    # ---- reproducibility proof: the bundle's scripts retrain on E1/E2 and must give back the recorded metric
    check("manifest records the expected metrics", bool(man.get("expected_metrics")), str(man.get("limitations")))
    vr = c.post(f"/exports/{exp}/verify")
    repro = (vr.json() or {}).get("reproducibility") or {}
    check("bundle reproduces the main metric (verified)", vr.status_code == 200 and repro.get("status") == "verified", str(repro)[:600])
    check("every re-trained model matches its recorded metric", bool(repro.get("checks")) and all(x["match"] for x in repro["checks"]), str(repro.get("checks"))[:400])

    # ---- promotion + prediction
    mv = next(n for n in ex["node_runs"] if types[n["node_id"]] == "model.register")["result_refs"][0]["ref"]
    bad = c.post("/registry/promotions", json={"model_version_id": mv, "alias": "production", "approval_id": approval_ids[0]})
    check("promotion without a promote:<model> L3 approval refused", bad.status_code == 403, bad.text[:200])
    ap_id = c.post("/approvals", json={"workflow_version_id": vid, "operation_classes": ["L3"], "node_ids": [f"promote:{mv}"],
                                       "method": "explicit_click"}).json()["approval_id"]
    pr = c.post("/registry/promotions", json={"model_version_id": mv, "alias": "production", "approval_id": ap_id})
    check("promotion with L3 approval", pr.status_code == 200 and pr.json()["checks"].get("alias_set"), pr.text[:300])
    check("promotion records reproducible=true", pr.json()["checks"].get("reproducible") is True, pr.text[:300])
    check("alias really set on E2", c.get(f"/models/registry/{mv}").json().get("alias") == "production")
    prev = c.get(f"/datasets/{imp.json()['dataset_id']}/preview").json()
    rows = [{k: v for k, v in row.items() if k != a.target} for row in (prev.get("rows") or prev.get("data") or [])[:3]]
    pred = c.post("/inference/predict", json={"model_version_id": mv, "records": rows})
    check("prediction via E2", pred.status_code == 200 and len(pred.json()["predictions"]) == len(rows) > 0, pred.text[:300])
    bad_pred = c.post("/inference/predict", json={"model_version_id": mv, "records": [{"unknown_col": 1}]})
    check("wrong columns -> error or schema_warnings", bad_pred.status_code >= 400 or bool(bad_pred.json().get("schema_warnings")), bad_pred.text[:200])

    # ---- audit journal
    actions = {x["action"] for x in c.get("/audit", params={"project_id": project}).json()}
    want = {"validation_run", "approval_created", "execution_requested", "execution_finished", "final_test_run", "export_created"}
    check("audit journal covers the critical actions", want <= actions, str(want - actions))
    check("audit journal has model_promoted", any(x["action"] == "model_promoted" for x in c.get("/audit").json()))

    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
    return 0 if all(RESULTS) else 1


def wait(c: httpx.Client, eid: str, timeout: float = 900) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        e = c.get(f"/executions/{eid}").json()
        if e["status"] in ("succeeded", "failed", "cancelled"):
            return e
        time.sleep(2)
    return c.get(f"/executions/{eid}").json()


def sse(c: httpx.Client, eid: str, last: int) -> list:
    out, cur = [], None
    with c.stream("GET", f"/executions/{eid}/events", headers={"Last-Event-ID": str(last)}) as r:
        for line in r.iter_lines():
            if line.startswith("id: "):
                cur = int(line[4:])
            elif line.startswith("data: ") and cur is not None:
                out.append((cur, line[6:]))
                cur = None
    return out


if __name__ == "__main__":
    sys.exit(main())
