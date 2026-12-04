"""Command-line client for the lab. Uses only the standard library, so any Python 3.9+ can run it.

It sends jobs to the lab server, so they follow the same rules as in the dashboard:
one job at a time, locked splits, and only real results.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

URL = "http://127.0.0.1:8600"


def call(path, body=None):
    request = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=240) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace")
        try:
            text = json.loads(text)["detail"]
        except (ValueError, KeyError, TypeError):
            pass
        sys.exit("Error: %s" % text)
    except urllib.error.URLError:
        sys.exit("The lab isn't running. From automl_projects, run: docker compose up -d --build")


def parse_setting(text, specs):
    name, separator, value = text.partition("=")
    if not separator or name not in specs:
        sys.exit("Unknown setting '%s'. Available: %s" % (text, ", ".join(specs)))
    kind = specs[name]["type"]
    try:
        if kind == "int":
            return name, int(value)
        if kind == "float":
            return name, float(value)
    except ValueError:
        sys.exit("%s must be a number." % name)
    if kind == "bool":
        if value not in ("true", "false"):
            sys.exit("%s must be true or false." % name)
        return name, value == "true"
    return name, value.split(",") if kind == "multi" else value


def train(library):
    parser = argparse.ArgumentParser(description="Train %s in the AutoML lab." % library)
    parser.add_argument("--settings", action="store_true", help="list the settings you can change, then exit")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="change a setting, for example: --set time_limit_s=30")
    parser.add_argument("--split", help="use an existing split ID")
    parser.add_argument("--dataset", default="synthetic:" + library)
    parser.add_argument("--target")
    parser.add_argument("--task", choices=["binary", "multiclass", "regression"])
    parser.add_argument("--rows", type=int)
    parser.add_argument("--seed", type=int, default=42, help="seed for the data and split")
    parser.add_argument("--drop", action="append", default=[], help="drop a column (can be repeated)")
    args = parser.parse_args()

    info = call("/api/libraries/%s/controls" % library)
    if not info["schema"]:
        sys.exit("Not available: %s" % info["lab"]["reason"])
    specs = {c["name"]: c for c in info["schema"]["controls"]}
    if info["lab"]["testing"] != "tested":
        print("Note: %s is marked '%s'." % (library, info["lab"]["testing"]))
    if args.settings:
        for c in specs.values():
            limits = c.get("options") or ([c["min"], c["max"]] if "min" in c else "true or false")
            print("%s (default: %s, allowed: %s)\n    %s" % (c["name"], c["default"], limits, c["help"]))
        return
    controls = dict(parse_setting(s, specs) for s in args.set)

    split_id = args.split
    if not split_id:
        query = {"ref": args.dataset, "seed": args.seed}
        if args.rows:
            query["rows"] = args.rows
        data = call("/api/datasets/preview?" + urllib.parse.urlencode(query))
        target = args.target or data["target"]
        column = next((c for c in data["columns"] if c["name"] == target), None)
        if column is None:
            sys.exit("Choose a target column with --target.")
        task = args.task or column["suggested_task"]
        if task is None:
            sys.exit("Choose a task with --task.")
        suspects = [c["name"] for c in data["columns"]
                    if c["likely_id"] and c["name"] not in args.drop and c["name"] != target]
        drop = args.drop + (suspects if args.dataset.startswith("synthetic:") else [])
        if suspects:
            action = "Dropped" if args.dataset.startswith("synthetic:") else "Kept (use --drop to remove)"
            print("%s possible ID columns: %s" % (action, ", ".join(suspects)))
        created = call("/api/splits", {"dataset": args.dataset, "target": target, "task": task, "drop": drop,
                                       "rows": args.rows, "seed": args.seed})
        split_id = created["split"]["id"]
        for note in created["split"]["notes"]:
            print("Note:", note)
    run = call("/api/runs", {"library": library, "split_id": split_id, "controls": controls})
    print("Split: %s\nRun:   %s (waiting for its turn)" % (split_id, run["id"]))

    last = 0
    try:
        while True:
            update = call("/api/runs/%s/events?after=%d" % (run["id"], last))
            for event in update["events"]:
                last = event["n"]
                print("%7.1fs  [%s] %s" % (event["elapsed_s"], event["source"], event["message"]))
            if update["state"] not in ("queued", "running"):
                break
            time.sleep(1)
    except KeyboardInterrupt:
        call("/api/runs/%s/cancel" % run["id"], {})
        sys.exit("\nCancelling run %s." % run["id"])

    details = call("/api/runs/" + run["id"])
    if not details["result"]:
        sys.exit("The run ended as '%s': %s" % (update["state"], update["error"] or "no error message"))
    print("Test scores:")
    for name, value in details["result"]["test_scores"].items():
        print("  %-10s %.4f" % (name, value))
    print("See the full trace at %s, or make a prediction with: python predict.py %s" % (URL, run["id"]))


def predict(library):
    parser = argparse.ArgumentParser(description="Make a prediction with a trained %s model." % library)
    parser.add_argument("run_id")
    parser.add_argument("--input", action="append", default=[], metavar="COLUMN=VALUE",
                        help="change one value (the others use their typical training value)")
    args = parser.parse_args()
    details = call("/api/runs/" + urllib.parse.quote(args.run_id, safe=""))
    if details["status"]["library"] != library:
        sys.exit("That run belongs to %s." % details["status"]["library"])
    split = call("/api/splits/" + details["status"]["split_id"])
    inputs = {c["name"]: c["typical"] for c in split["features"]}
    for text in args.input:
        name, separator, value = text.partition("=")
        if not separator or name not in inputs:
            sys.exit("Unknown column '%s'. Available: %s" % (name, ", ".join(inputs)))
        inputs[name] = value
    print(json.dumps(call("/api/runs/%s/predict" % args.run_id, {"inputs": inputs}), indent=2, ensure_ascii=False))
