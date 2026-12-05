"""AI Studio — Sandbox runner: executes E4 custom component code, isolated.

Layers of isolation:
  container  no internet (internal docker network), read-only filesystem, non-root, no capabilities,
             pids / memory / cpu limits (docker-compose.yml)
  process    one fresh `python -I` subprocess per run, empty env, private temp dir,
             CPU-time / memory / file-size / open-files limits (POSIX), wall-clock timeout, killed as a group
  contract   code defines run(inputs, params) -> dict; inputs/params/outputs travel as JSON only
Only callers holding SANDBOX_TOKEN (admin-service, e4-studio-service) are served.
"""
import hmac
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

TOKEN = os.getenv("SANDBOX_TOKEN", "")
MAX_TIMEOUT_S = float(os.getenv("SANDBOX_MAX_TIMEOUT_S", "60"))
MEMORY_BYTES = int(os.getenv("SANDBOX_MEMORY_MB", "512")) * 1024 * 1024
MAX_OUTPUT = 64_000
MAX_CONCURRENT = int(os.getenv("SANDBOX_CONCURRENCY", "2"))
_slots = threading.BoundedSemaphore(MAX_CONCURRENT)
SLOT_WAIT_S = float(os.getenv("SANDBOX_SLOT_WAIT_S", "30"))

HARNESS = r'''
import json, runpy, sys
data = json.load(open("input.json", encoding="utf-8"))
ns = runpy.run_path("component.py", run_name="component")
out = ns["run"](data["inputs"], data["params"])
if not isinstance(out, dict):
    raise TypeError("run() doit renvoyer un dict {port_de_sortie: valeur}, reçu : " + type(out).__name__)
with open("output.json", "w", encoding="utf-8") as f:
    json.dump(out, f, default=str)
'''

app = FastAPI(title="AI Studio - Sandbox runner", version="1.0.0")


class RunRequest(BaseModel):
    code: str = Field(min_length=1, max_length=100_000)
    inputs: Dict[str, Any] = Field(default_factory=dict)
    params: Dict[str, Any] = Field(default_factory=dict)
    timeout_s: float = Field(10.0, gt=0)


def _limits(timeout_s: float):
    """POSIX only (the container); returns None elsewhere so local tests still run."""
    if os.name != "posix":
        return None
    import resource

    def apply() -> None:
        os.setsid()
        cpu = int(timeout_s) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
        resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    return apply


def _kill(p: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(p.pid, signal.SIGKILL)
        else:
            p.kill()
    except (ProcessLookupError, PermissionError) as e:
        logger.warning("Could not kill sandbox process %s: %s", p.pid, e)


def run_code(req: RunRequest) -> Dict[str, Any]:
    timeout = min(req.timeout_s, MAX_TIMEOUT_S)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="run_") as tmp:
        d = Path(tmp)
        (d / "component.py").write_text(req.code, encoding="utf-8")
        (d / "harness.py").write_text(HARNESS, encoding="utf-8")
        (d / "input.json").write_text(json.dumps({"inputs": req.inputs, "params": req.params}), encoding="utf-8")
        env = {"PATH": os.defpath, "HOME": tmp, "TMPDIR": tmp, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        # Output goes to files, not pipes: RLIMIT_FSIZE then caps it, so a print loop cannot fill this server's memory.
        with open(d / "stdout.txt", "wb") as fo, open(d / "stderr.txt", "wb") as fe:
            p = subprocess.Popen([sys.executable, "-I", "harness.py"], cwd=tmp, env=env, stdin=subprocess.DEVNULL,
                                 stdout=fo, stderr=fe, preexec_fn=_limits(timeout))  # noqa: PLW1509
            try:
                p.wait(timeout=timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                _kill(p)
                p.wait()
                timed_out = True
        out, err = _tail(d / "stdout.txt"), _tail(d / "stderr.txt")
        if timed_out:
            return _result("timeout", None, out, err, started, f"Temps dépassé ({timeout:g} s).")
        if p.returncode != 0:
            lines = err.decode("utf-8", "replace").strip().splitlines()
            return _result("failed", None, out, err, started, lines[-1] if lines else f"Code de sortie {p.returncode}.")
        try:
            outputs = json.loads((d / "output.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return _result("failed", None, out, err, started, f"Sortie illisible : {e}")
        return _result("succeeded", outputs, out, err, started, None)


def _tail(path: Path) -> bytes:
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - MAX_OUTPUT))
        return f.read()


def _result(st: str, outputs: Optional[dict], out: bytes, err: bytes, started: float, error: Optional[str]) -> Dict[str, Any]:
    return {"status": st, "outputs": outputs, "error": error, "duration_ms": int((time.monotonic() - started) * 1000),
            "stdout": out.decode("utf-8", "replace")[-MAX_OUTPUT:], "stderr": err.decode("utf-8", "replace")[-MAX_OUTPUT:]}


@app.get("/health/live")
def live():
    return {"status": "ok", "service": "sandbox-runner", "configured": bool(TOKEN)}


@app.post("/run")
def run(req: RunRequest, authorization: Optional[str] = Header(None)):
    if not TOKEN:
        raise HTTPException(503, {"code": "SANDBOX_TOKEN_MISSING", "message": "SANDBOX_TOKEN n'est pas configuré : exécution désactivée."})
    if not hmac.compare_digest(authorization or "", f"Bearer {TOKEN}"):
        raise HTTPException(401, {"code": "UNAUTHORIZED", "message": "Jeton du bac à sable requis."})
    if not _slots.acquire(timeout=SLOT_WAIT_S):  # wait for a free slot; 429 only if the sandbox stays full
        return JSONResponse(status_code=429, content={"code": "SANDBOX_BUSY", "message": "Bac à sable occupé, réessayez."})
    try:
        return run_code(req)
    finally:
        _slots.release()
