"""Run one real training job. Started by jobs.py inside the library's own environment:

    /opt/envs/<library>/bin/python -m lab.runner <run_id>

Every adapter.py defines a class named Adapter with these methods:

    __init__(meta, controls, run_dir, log)
    fit(X, y)              train using the training rows only
    collect_trace()        return real evidence and add "library" events to the log
    predict(X)             see evaluate.py for the expected shape
    save(model_dir)
    load(model_dir)        restore the model in a new process
"""
import importlib.util
import platform
import sys
import time
import traceback

from .contracts import LabError, library_folder, read_json, run_dir, write_json
from .events import EventLog

PACKAGES = ["numpy", "pandas", "scikit-learn", "flaml", "autogluon.tabular", "h2o", "pycaret", "tpot",
            "auto-sklearn", "tabpfn", "lightgbm", "xgboost", "catboost", "torch"]


def load_adapter(library):
    path = library_folder(library) / "adapter.py"
    spec = importlib.util.spec_from_file_location("lab_adapter", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Adapter


def environment_info():
    from importlib import metadata

    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    info = {"python": platform.python_version(), "packages": versions, "device": "cpu"}
    if "torch" in versions:
        import torch

        if torch.cuda.is_available():
            raise LabError("A GPU is visible, but this lab only trains on the CPU.")
    return info


def execute(run_id):
    folder = run_dir(run_id)
    config = read_json(folder / "config.json")
    log = EventLog(folder)
    controls = config["controls"]

    env = environment_info()
    log.add("measured", "setup", "Environment ready (CPU only)", env)

    from .evaluate import PRIMARY, permutation_importance, score, timed_predict
    from .frames import load_part

    X, y, meta = load_part(config["split_id"], "train")
    log.add("measured", "data", "Loaded the training data (the test data has not been opened)",
            {"rows": len(X), "features": len(meta["features"]), "task": meta["task"]},
            evidence="config.json")

    adapter = load_adapter(config["library"])(meta, controls, folder, log)
    log.add("measured", "train", "Training started", {"settings": controls}, evidence="config.json")
    start = time.perf_counter()
    adapter.fit(X, y)
    fit_s = time.perf_counter() - start
    log.add("measured", "train", "Training finished",
            {"fit_seconds": round(fit_s, 3), "requested_seconds": controls.get("time_limit_s")})

    trace = adapter.collect_trace()
    write_json(folder / "trace.json", trace)

    model_dir = folder / "model"
    model_dir.mkdir(exist_ok=True)
    adapter.save(model_dir)
    size = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file())
    log.add("measured", "save", "Model saved", {"bytes": size})

    # The search and the model are final, so the test data can now be opened.
    X_test, y_test, _ = load_part(config["split_id"], "test")
    pred, seconds = timed_predict(adapter.predict, X_test, meta)
    scores = score(y_test, pred, meta)
    metric, higher = PRIMARY[meta["task"]]
    log.add("measured", "test", "Scored the model on the test data", scores, evidence="result.json")

    explanation = permutation_importance(adapter.predict, X_test, y_test, meta, controls.get("seed", 42))
    log.add("measured", "explain", "Measured permutation importance on the test data",
            {"rows_used": explanation["rows_used"], "repeats": explanation["repeats"]},
            evidence="result.json")

    write_json(folder / "result.json", {
        "run_id": run_id,
        "library": config["library"],
        "split_id": config["split_id"],
        "controls": controls,
        "task": meta["task"],
        "primary_metric": metric,
        "higher_is_better": higher,
        "test_scores": scores,
        "timing": {
            "requested_seconds": controls.get("time_limit_s"),
            "fit_seconds": fit_s,
            "test_predict_seconds": seconds,
            "test_rows": len(X_test),
        },
        "model_bytes": size,
        "explanation": explanation,
        "environment": env,
    })


def main():
    run_id = sys.argv[1]
    try:
        execute(run_id)
    except BaseException as e:  # the real error is always saved; a failed run never has a result
        traceback.print_exc()
        folder = run_dir(run_id)
        (folder / "result.json").unlink(missing_ok=True)
        write_json(folder / "error.json", {"type": type(e).__name__, "message": str(e) or repr(e),
                                           "traceback": traceback.format_exc()})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
