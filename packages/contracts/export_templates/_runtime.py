"""Shared helpers of an AI Studio export bundle (standard library only). Do not edit by hand.

The bundle re-runs its steps against the platform services and proves reproducibility: the main metric of every
trained model must come back equal to the one recorded at export time.
Environment: E1_SERVICE_URL, E2_SERVICE_URL, AISTUDIO_SERVICE_TOKEN (never stored in the bundle), optional AISTUDIO_RUN_ID.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

STATE = Path(__file__).resolve().parent.parent / "state.json"
TERMINAL = ("succeeded", "failed", "cancelled")
POLL_S = float(os.environ.get("AISTUDIO_POLL_S", "2"))
TIMEOUT_S = float(os.environ.get("AISTUDIO_TIMEOUT_S", "900"))


def run_id():
    return os.environ.get("AISTUDIO_RUN_ID", "bundle")


def call(owner, method, path, body=None, idem=None):
    base = os.environ.get(f"{owner}_SERVICE_URL", "").rstrip("/")
    if not base:
        sys.exit(f"{owner}_SERVICE_URL is not set: cannot reach {owner}.")
    headers = {"Authorization": "Bearer " + os.environ.get("AISTUDIO_SERVICE_TOKEN", ""), "Content-Type": "application/json"}
    if idem:
        headers["Idempotency-Key"] = idem
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        sys.exit(f"{owner} {method} {path} -> {e.code}: {e.read().decode()[:300]}")
    except urllib.error.URLError as e:
        sys.exit(f"{owner} unreachable on {method} {path}: {e.reason}")


def _state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(node_id, outputs):
    state = _state()
    state[node_id] = outputs
    STATE.write_text(json.dumps(state, sort_keys=True))


def ref(inputs, port):
    """Reference produced upstream for one input port: inputs = {port: [{"node": id, "port": name}, ...]}."""
    src = inputs[port][0]
    return _state()[src["node"]][src["port"]]


def wait_job(owner, path):
    """Polls a job or study until it ends; returns the final JSON."""
    t0 = time.time()
    while True:
        j = call(owner, "GET", path)
        if j.get("status") in TERMINAL:
            return j
        if time.time() - t0 > TIMEOUT_S:
            sys.exit(f"Timeout waiting for {path}")
        time.sleep(POLL_S)


def report(payload):
    """One machine-readable line: the verifier of the platform parses it."""
    print("REPRO " + json.dumps(payload, sort_keys=True))
