"""
AutoML lab server: datasets, real training runs and the dashboard.

Start it with Docker from this folder:  docker compose up -d --build
Then open:                               http://localhost:8600
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from integration_hub import (BASE_DIR, PROJECTS_META, arbitrate_automl_choice, get_manual_content,
                             get_selection_process)
from lab import data
from lab.contracts import LIBRARIES, LabError, library_status, load_controls, read_json, run_dir
from lab.events import read_events
from lab.jobs import JobManager

STATIC_DIR = os.path.join(BASE_DIR, "static")
MAX_LOG_BYTES = 200_000
TEXT_SUFFIXES = {".log", ".txt", ".json", ".jsonl", ".csv"}

jobs = JobManager()


@asynccontextmanager
async def lifespan(_: FastAPI):
    jobs.start()
    yield


app = FastAPI(title="AutoML lab", version="2.0.0", lifespan=lifespan)

# The lab has no login, so it only accepts requests from its own pages on this PC.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    if request.method not in ("GET", "HEAD"):
        origin = request.headers.get("origin")
        cross_site = request.headers.get("sec-fetch-site") not in (None, "same-origin", "none")
        if cross_site or (origin and urlsplit(origin).netloc != request.headers.get("host")):
            return JSONResponse({"detail": "Requests from other websites are not allowed."}, status_code=403)
    return await call_next(request)


@app.exception_handler(LabError)
async def lab_error(_: Request, exc: LabError):
    return JSONResponse({"detail": str(exc)}, status_code=400)


class SplitRequest(BaseModel):
    dataset: str
    target: str
    task: Literal["binary", "multiclass", "regression"]
    drop: List[str] = Field(default_factory=list)
    rows: Optional[int] = None
    test_size: float = 0.2
    seed: int = Field(42, ge=0, le=999_999)


class RunRequest(BaseModel):
    library: str
    split_id: str
    controls: Dict[str, Any] = Field(default_factory=dict)


class PredictRequest(BaseModel):
    inputs: Dict[str, Any]


class GuideRequest(BaseModel):
    priority: str = "accuracy"
    env: str = "python"
    max_latency_ms: float = 50.0
    requires_audit: bool = False
    budget_tight: bool = False


# ---------------------------------------------------------------- reference
def _known(project_id: str) -> None:
    if project_id not in PROJECTS_META:
        raise HTTPException(status_code=404, detail="Project not found")


@app.get("/api/projects")
def list_projects():
    """Reference information about each library, and whether it can train for real."""
    return {"projects": [{**meta, "lab": library_status(pid)} for pid, meta in PROJECTS_META.items()]}


@app.get("/api/project/{project_id}/manual")
def project_manual(project_id: str):
    _known(project_id)
    return {"project_id": project_id, "manual": get_manual_content(project_id)}


@app.get("/api/project/{project_id}/selection-process")
def selection_process(project_id: str):
    _known(project_id)
    return get_selection_process(project_id)


@app.post("/api/arbitrate-framework")
def framework_guide(req: GuideRequest):
    try:
        return arbitrate_automl_choice(req.model_dump())
    except ValueError as e:
        raise LabError(str(e))


@app.get("/api/master-manual")
def master_manual():
    path = Path(BASE_DIR) / "MASTER_AUTOML_MANUAL.md"
    return {"manual": path.read_text(encoding="utf-8")}


@app.get("/api/selection-guide")
def selection_guide():
    path = Path(BASE_DIR) / "SELECTION_ET_INTEGRATION_AUTOML.md"
    return {"manual": path.read_text(encoding="utf-8")}


# ----------------------------------------------------------------- datasets
@app.get("/api/datasets")
def datasets():
    return {"datasets": data.list_datasets()}


@app.post("/api/datasets/upload")
async def upload(request: Request, name: str = "data.csv"):
    """The request body is the CSV itself. Reading stops as soon as it's too large."""
    content = bytearray()
    async for chunk in request.stream():
        content.extend(chunk)
        if len(content) > data.MAX_BYTES:
            raise LabError("The file is larger than 50 MB.")
    return data.save_upload(name, bytes(content))


@app.get("/api/datasets/preview")
def dataset_preview(ref: str, rows: Optional[int] = None, seed: int = 42):
    return data.preview(ref, rows, seed)


@app.get("/api/splits")
def splits():
    return {"splits": data.list_splits()}


@app.post("/api/splits")
def create_split(req: SplitRequest):
    """Create a locked split, then start its baseline."""
    split = data.create_split(req.dataset, req.target, req.task, req.drop, req.rows, req.test_size, req.seed)
    return {"split": split, "baseline_run": jobs.ensure_baseline(split["id"])}


@app.get("/api/splits/{split_id}")
def get_split(split_id: str):
    return data.get_split(split_id)


# --------------------------------------------------------------------- runs
@app.get("/api/libraries/{library}/controls")
def controls(library: str):
    status = library_status(library)
    if status["status"] != "ready":
        return {"lab": status, "schema": None}
    return {"lab": status, "schema": load_controls(library)}


@app.get("/api/runs")
def list_runs(split_id: Optional[str] = None):
    runs = jobs.list()
    return {"runs": [r for r in runs if split_id in (None, r["split_id"])]}


@app.post("/api/runs", status_code=202)
def start_run(req: RunRequest):
    if req.library not in LIBRARIES:
        raise HTTPException(status_code=404, detail="Unknown library")
    return jobs.submit(req.library, req.split_id, req.controls)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    """Status and settings, plus the trace and result when they exist. Failed runs have no scores."""
    status = jobs.get(run_id)
    folder = run_dir(run_id)
    out = {"status": status, "config": read_json(folder / "config.json"),
           "result": None, "trace": None, "error": None}
    if status["state"] == "succeeded":
        out["result"] = read_json(folder / "result.json")
        out["trace"] = read_json(folder / "trace.json")
    elif (folder / "error.json").exists():
        out["error"] = read_json(folder / "error.json")
    out["files"] = sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix in TEXT_SUFFIXES)
    return out


@app.post("/api/runs/{run_id}/cancel", status_code=202)
def cancel_run(run_id: str):
    return jobs.cancel(run_id)


@app.get("/api/runs/{run_id}/events")
def run_events(run_id: str, after: int = 0):
    status = jobs.get(run_id)
    return {"state": status["state"], "error": status["error"], "events": read_events(run_dir(run_id), after)}


@app.get("/api/runs/{run_id}/files/{name}", response_class=PlainTextResponse)
def run_file(run_id: str, name: str):
    """The raw evidence. Only text files directly inside the run folder can be read."""
    jobs.get(run_id)
    folder = run_dir(run_id)
    allowed = {p.name: p for p in folder.iterdir()
               if p.is_file() and not p.is_symlink() and p.suffix in TEXT_SUFFIXES}
    if name not in allowed:
        raise HTTPException(status_code=404, detail="File not found")
    path = allowed[name]
    size = path.stat().st_size
    with open(path, "rb") as f:
        if size > MAX_LOG_BYTES:
            f.seek(size - MAX_LOG_BYTES)
        text = f.read(MAX_LOG_BYTES).decode("utf-8", errors="replace")
    if size > MAX_LOG_BYTES:
        text = "[Showing only the last %d of %d bytes]\n" % (MAX_LOG_BYTES, size) + text
    return PlainTextResponse(text, headers={"X-Content-Type-Options": "nosniff"})


@app.post("/api/runs/{run_id}/predict")
def predict(run_id: str, req: PredictRequest):
    return jobs.predict(run_id, req.inputs)


@app.get("/api/compare")
def compare(ids: str):
    """Compare finished runs, but only if they used exactly the same split."""
    run_ids = list(dict.fromkeys(i for i in ids.split(",") if i))
    if not 2 <= len(run_ids) <= 10:
        raise LabError("Choose between 2 and 10 different runs.")
    results = []
    for run_id in run_ids:
        status = jobs.get(run_id)
        if status["state"] != "succeeded":
            raise LabError("Run %s didn't succeed, so it has no scores to compare." % run_id)
        results.append(read_json(run_dir(run_id) / "result.json"))
    if len({r["split_id"] for r in results}) > 1:
        raise LabError("These runs used different splits, so comparing their scores wouldn't be fair.")
    metric, higher = results[0]["primary_metric"], results[0]["higher_is_better"]
    results.sort(key=lambda r: r["test_scores"][metric], reverse=higher)
    return {
        "split": data.get_split(results[0]["split_id"]),
        "primary_metric": metric,
        "higher_is_better": higher,
        "runs": results,
        "warning": "If you keep changing settings to improve these test scores, the scores become too "
                   "optimistic. Small differences may also be due to chance: one split can't show which "
                   "library is better in general.",
    }


# ---------------------------------------------------------------- dashboard
@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"), headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    raise SystemExit("Start the lab with Docker: docker compose up -d --build\nThen open http://localhost:8600")
