"""The options of the pipeline type (contamination, k…) are sent to E2 with each training, and changing them is another run."""
import copy

from fastapi.testclient import TestClient

try:
    from test_e4_studio import create, e4, full_spec, run, with_mocks  # noqa: F401  (e4: fixture)
except ImportError:
    from tests.test_e4_studio import create, e4, full_spec, run, with_mocks  # noqa: F401


def test_task_options_are_sent_with_the_training(e4, monkeypatch):
    m = e4()
    with_mocks(m)
    spec = full_spec()
    spec["metadata"]["task_options"] = {"contamination": 0.05, "k": 50}
    sent = []
    real = m.adapters._call
    monkeypatch.setattr(m.adapters, "_call", lambda owner, method, path, *a, **k: (sent.append((path, k.get("body") or (a[1] if len(a) > 1 else None))), real(owner, method, path, *a, **k))[1])
    with TestClient(m.app) as c:
        run(c, m, create(c, spec)[1])
    jobs = [b for path, b in sent if path == "/training/jobs"]
    assert len(jobs) == 2 and all(b["task_options"] == {"contamination": 0.05, "k": 50} for b in jobs)

    other = copy.deepcopy(spec)
    other["metadata"]["task_options"]["contamination"] = 0.1
    before, after = m.node_keys(spec), m.node_keys(other)
    assert before["t0"] != after["t0"] and before["sp"] == after["sp"] and before["pp"] == after["pp"]
