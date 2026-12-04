"""Load a saved model in a new process and predict one row.

    /opt/envs/<library>/bin/python -m lab.predict <run_id>     (JSON inputs on stdin)

Libraries may print other text, so the result is the line that starts with MARKER.
"""
import json
import sys
import time

MARKER = "LAB_RESULT:"


def main():
    started = time.perf_counter()
    inputs = json.loads(sys.stdin.read())

    import pandas as pd

    from .contracts import LabError, read_json, run_dir, split_dir
    from .evaluate import timed_predict, what_if
    from .events import EventLog
    from .frames import to_features
    from .runner import environment_info, load_adapter

    try:
        folder = run_dir(sys.argv[1])
        config = read_json(folder / "config.json")
        meta = read_json(split_dir(config["split_id"]) / "split.json")
        environment_info()  # also checks that no GPU is visible

        names = [c["name"] for c in meta["features"]]
        unknown = sorted(set(inputs) - set(names))
        missing = sorted(set(names) - set(inputs))
        if unknown or missing:
            raise LabError("Inputs don't match the model. Missing: %s. Unknown: %s."
                           % (", ".join(missing) or "none", ", ".join(unknown) or "none"))
        row = to_features(pd.DataFrame([{n: (None if inputs[n] == "" else inputs[n]) for n in names}]), meta)

        adapter = load_adapter(config["library"])(meta, config["controls"], folder, EventLog(folder))
        adapter.load(folder / "model")
        startup_s = time.perf_counter() - started

        pred, seconds = timed_predict(adapter.predict, row, meta)
        out = {
            "startup_ms": round(startup_s * 1000, 1),
            "predict_ms": round(seconds * 1000, 2),
            "what_if": what_if(adapter.predict, row, meta),
        }
        if meta["task"] == "regression":
            out["prediction"] = float(pred[0])
        else:
            out["probabilities"] = {c: float(p) for c, p in zip(meta["classes"], pred[0])}
            out["prediction"] = meta["classes"][int(pred[0].argmax())]
    except LabError as e:
        out = {"error": str(e)}
    print("\n" + MARKER + json.dumps(out, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
