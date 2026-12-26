import numpy as np
import pandas as pd

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service


def test_run_duration_is_never_negative_when_the_clock_is_set_back(tmp_path, monkeypatch):
    """Docker Desktop corrects its clock after the PC sleeps: a run finished "before" it started (-1.386 s)."""
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    load_service("e2-training-service", tmp_path / "e2_clock.db", monkeypatch)
    from app.engine import trainer

    ticks = iter(range(10_000_000, 0, -1))
    monkeypatch.setattr(trainer.time, "time", lambda: float(next(ticks)))  # every reading is earlier than the last one
    X = pd.DataFrame({"a": [0.0, 1.0] * 10})
    y = np.array([0, 1] * 10)
    res = trainer.train_model("logistic_regression", X, y, X, y, run_id="run_clock_test")
    assert res["duration_s"] >= 0
