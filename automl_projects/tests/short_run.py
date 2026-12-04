"""Start one short real run through the lab API, then load the model and make a prediction.

This only checks that a library starts. It doesn't prove that its results are reliable.

    python tests/short_run.py LIBRARY TASK [SETTINGS_JSON] [ROWS]
    python tests/short_run.py 02_flaml binary "{\"time_limit_s\": 8}" 400
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lab.cli import call  # noqa: E402

MAX_WAIT_S = 1700


def main():
    library, task = sys.argv[1:3]
    settings = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    rows = int(sys.argv[4]) if len(sys.argv) > 4 else 400

    data = call("/api/datasets/preview?ref=synthetic:%s&rows=%d" % (library, rows))
    drop = [c["name"] for c in data["columns"] if c["likely_id"]]
    made = call("/api/splits", {"dataset": data["ref"], "target": data["target"], "task": task,
                                "drop": drop, "rows": rows})
    split, baseline = made["split"], made["baseline_run"]
    print("split %s %s | dropped %s" % (split["id"], split["rows"], drop))

    run = call("/api/runs", {"library": library, "split_id": split["id"], "controls": settings})
    print("run", run["id"], flush=True)
    started = time.time()
    while True:
        details = call("/api/runs/" + run["id"])
        if details["status"]["state"] not in ("queued", "running"):
            break
        if time.time() - started > MAX_WAIT_S:
            sys.exit("Still %s after %d s." % (details["status"]["state"], MAX_WAIT_S))
        time.sleep(2)

    print("state: %s | error: %s" % (details["status"]["state"], details["status"]["error"]))
    for event in call("/api/runs/%s/events" % run["id"])["events"]:
        print("  [%s] %s" % (event["source"], event["message"]))
    print("baseline:", call("/api/runs/" + baseline["id"])["status"]["state"])
    if not details["result"]:
        sys.exit((details["error"] or {}).get("traceback", "No traceback. See output.log.")[-2000:])

    result, trace = details["result"], details["trace"]
    print("test scores:", {k: round(v, 4) for k, v in result["test_scores"].items()},
          "| training %.1f s" % result["timing"]["fit_seconds"])
    print("trace lists:", {k: len(v) for k, v in trace.items() if isinstance(v, list)},
          "| final:", trace["final_model"]["name"])
    inputs = {f["name"]: f["typical"] for f in split["features"]}
    answer = call("/api/runs/%s/predict" % run["id"], {"inputs": inputs})
    print("prediction:", {k: v for k, v in answer.items() if k != "what_if"},
          "| what-if rows:", len(answer["what_if"]["changes"]))


if __name__ == "__main__":
    main()
