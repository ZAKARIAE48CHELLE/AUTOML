"""The trace: one JSON line per event, each labelled with where it came from."""
import json
import threading
import time
from pathlib import Path

# library  = read from the library's own logs or API
# measured = measured by our runner (time, scores, sizes)
# derived  = follows from a rule we state in the event
SOURCES = ("library", "measured", "derived")

NO_REASON = "reason not provided by the library"


class EventLog:
    def __init__(self, run_dir):
        self.path = Path(run_dir) / "events.jsonl"
        self.started = time.time()
        self.count = 0
        self.lock = threading.Lock()  # adapters may log from a background thread

    def add(self, source, phase, message, data=None, evidence=None, rule=None):
        """`evidence` names the file in the run folder that proves the event."""
        if source not in SOURCES:
            raise ValueError("Unknown event source: %s" % source)
        if source == "derived" and not rule:
            raise ValueError("A derived event must state its rule.")
        if source == "library" and not evidence:
            raise ValueError("A library event must name its evidence file.")
        with self.lock:
            self.count += 1
            event = {
                "n": self.count,
                "elapsed_s": round(time.time() - self.started, 3),
                "source": source,
                "phase": phase,
                "message": message,
                "data": data or {},
                "evidence": evidence,
                "rule": rule,
            }
            line = json.dumps(event, ensure_ascii=False, default=str)
            with open(str(self.path), "a", encoding="utf-8") as f:
                f.write(line + "\n")
        return event


def read_events(run_dir, after=0):
    path = Path(run_dir) / "events.jsonl"
    if not path.exists():
        return []
    events = []
    with open(str(path), encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):
                break  # the last line is still being written
            event = json.loads(line)
            if event["n"] > after:
                events.append(event)
    return events
