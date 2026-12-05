"""Queue, start, cancel and time out training runs. Only one job uses the CPU at a time."""
import json
import os
import queue
import signal
import subprocess
import threading
import time

import psutil

from . import data
from .contracts import (LabError, ROOT, RUNS_DIR, env_python, library_status, load_controls, new_id,
                        read_json, run_dir, validate_controls, write_json)
from .predict import MARKER

ACTIVE = ("queued", "running")
DEFAULT_TIMEOUT_S = 600
PREDICT_TIMEOUT_S = 180


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def child_env(library, threads):
    """Pass only what a run needs. No secrets are passed."""
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LAB_RUNS_DIR", "LAB_ENVS_DIR") if k in os.environ}
    env.update(PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
        env[name] = str(threads)
    if library == "08_agentic_automl" and os.environ.get("LAB_OLLAMA_URL"):
        env["LAB_OLLAMA_URL"] = os.environ["LAB_OLLAMA_URL"]
    return env


def stop_processes(proc):
    """Stop a job and everything it started (some libraries start workers or a Java server)."""
    found = {}
    try:
        for p in psutil.Process(proc.pid).children(recursive=True):
            found[p.pid] = p
    except psutil.NoSuchProcess:
        pass
    # Each job has its own session, so this also finds helpers whose parent has exited.
    for p in psutil.process_iter():
        try:
            if os.getsid(p.pid) == proc.pid:
                found[p.pid] = p
        except (ProcessLookupError, PermissionError):
            pass
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for p in found.values():
            try:
                p.send_signal(sig)
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(list(found.values()), timeout=5)
        found = {p.pid: p for p in alive}
        if not found:
            break
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


class JobManager:
    def __init__(self):
        self.queue = queue.Queue()
        self.lock = threading.RLock()        # protects status changes
        self.cpu = threading.Lock()          # held by the job or prediction using the CPU
        self.current = None                  # (run_id, process)
        self.cancelled = set()

    def start(self):
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        for status in self.list():
            if status["state"] in ACTIVE:
                self._update(status["id"], state="interrupted", finished=_now(),
                             error="The lab server stopped before this run finished.")
        threading.Thread(target=self._work, daemon=True, name="lab-worker").start()

    # ---- status ----
    def _update(self, run_id, **changes):
        with self.lock:
            path = run_dir(run_id) / "status.json"
            status = read_json(path)
            status.update(changes)
            write_json(path, status)
            return status

    def get(self, run_id):
        path = run_dir(run_id) / "status.json"
        if not path.exists():
            raise LabError("Unknown run.")
        with self.lock:
            return read_json(path)

    def list(self):
        if not RUNS_DIR.exists():
            return []
        with self.lock:
            runs = [read_json(p) for p in RUNS_DIR.glob("[0-9a-f]*/status.json")]
        return sorted(runs, key=lambda r: r["created_ts"], reverse=True)

    # ---- actions ----
    def submit(self, library, split_id, controls=None):
        status = library_status(library)
        if status["status"] != "ready":
            raise LabError(status["reason"])
        split = data.get_split(split_id)
        schema = load_controls(library)
        if split["task"] not in schema["tasks"]:
            raise LabError("This library doesn't support %s in the lab." % split["task"])
        settings = validate_controls(schema, controls, split["task"])
        run_id = new_id()
        folder = run_dir(run_id)
        folder.mkdir(parents=True)
        write_json(folder / "config.json", {"library": library, "split_id": split_id, "controls": settings})
        info = {"id": run_id, "library": library, "split_id": split_id, "state": "queued",
                "created": _now(), "created_ts": time.time(), "started": None, "finished": None, "error": None}
        write_json(folder / "status.json", info)
        self.queue.put(run_id)
        return info

    def ensure_baseline(self, split_id):
        """Each split gets one baseline run, unless one is already queued, running or finished."""
        for run in self.list():
            if (run["library"], run["split_id"]) == ("baseline", split_id) and \
                    run["state"] in ACTIVE + ("succeeded",):
                return run
        return self.submit("baseline", split_id)

    def cancel(self, run_id):
        with self.lock:
            status = self.get(run_id)
            if status["state"] not in ACTIVE:
                raise LabError("This run has already finished.")
            self.cancelled.add(run_id)
            if status["state"] == "queued":
                return self._update(run_id, state="cancelled", finished=_now())
        return status  # the worker stops the running process

    # ---- worker ----
    def _work(self):
        while True:
            run_id = self.queue.get()
            try:
                with self.cpu:
                    self._run(run_id)
            except Exception as e:
                try:
                    self._update(run_id, state="failed", finished=_now(),
                                 error="%s: %s" % (type(e).__name__, e))
                except Exception:
                    pass
            finally:
                self.cancelled.discard(run_id)

    def _run(self, run_id):
        with self.lock:
            if self.get(run_id)["state"] != "queued":
                return
            self._update(run_id, state="running", started=_now())
        folder = run_dir(run_id)
        config = read_json(folder / "config.json")
        timeout = config["controls"].get("hard_timeout_s", DEFAULT_TIMEOUT_S)
        threads = config["controls"].get("threads", 2)
        deadline = time.monotonic() + timeout
        reason = None
        with open(str(folder / "output.log"), "wb") as out:
            proc = subprocess.Popen(
                [str(env_python(config["library"])), "-m", "lab.runner", run_id],
                cwd=str(folder), env=child_env(config["library"], threads),
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            self.current = (run_id, proc)
            try:
                while proc.poll() is None:
                    if run_id in self.cancelled:
                        reason = "cancelled"
                    elif time.monotonic() > deadline:
                        reason = "timed_out"
                    if reason:
                        break
                    time.sleep(0.25)
            finally:
                stop_processes(proc)  # also cleans up helpers left behind by a finished run
                self.current = None

        if reason:
            (folder / "result.json").unlink(missing_ok=True)
            error = "Stopped after the %d s hard limit." % timeout if reason == "timed_out" else None
            self._update(run_id, state=reason, finished=_now(), error=error)
        elif proc.returncode == 0 and (folder / "result.json").exists():
            self._update(run_id, state="succeeded", finished=_now())
        else:
            (folder / "result.json").unlink(missing_ok=True)
            error_file = folder / "error.json"
            if error_file.exists():
                details = read_json(error_file)
                error = "%s: %s" % (details["type"], details["message"])
            elif proc.returncode == -signal.SIGKILL:
                error = "The process was killed, most likely because it ran out of memory (exit code -9)."
            else:
                error = "The process stopped with exit code %s. See output.log." % proc.returncode
            self._update(run_id, state="failed", finished=_now(), error=error)

    # ---- predictions ----
    def predict(self, run_id, inputs):
        status = self.get(run_id)
        if status["state"] != "succeeded":
            raise LabError("Only successful runs can make predictions.")
        if not self.cpu.acquire(blocking=False):
            raise LabError("The CPU is busy with another job. Wait for it to finish, then try again.")
        try:
            proc = subprocess.Popen(
                [str(env_python(status["library"])), "-m", "lab.predict", run_id],
                cwd=str(run_dir(run_id)), env=child_env(status["library"], 2),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True)
            try:
                stdout, stderr = proc.communicate(json.dumps(inputs), timeout=PREDICT_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                raise LabError("The prediction took longer than %d s." % PREDICT_TIMEOUT_S)
            finally:
                stop_processes(proc)
        finally:
            self.cpu.release()
        for line in reversed(stdout.splitlines()):
            if line.startswith(MARKER):
                result = json.loads(line[len(MARKER):])
                if "error" in result:
                    raise LabError(result["error"])
                return result
        last = (stderr.strip().splitlines() or ["no error output"])[-1]
        raise LabError("The prediction failed: %s" % last[:300])
