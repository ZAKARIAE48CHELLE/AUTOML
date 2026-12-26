"""The target column is the one of the split: a workflow built block by block never fills metadata.target."""
from fastapi.testclient import TestClient

try:
    from test_e4_studio import create, e4, full_spec, run, with_mocks  # noqa: F401  (e4: fixture)
except ImportError:
    from tests.test_e4_studio import create, e4, full_spec, run, with_mocks  # noqa: F401


def test_the_target_of_the_split_is_enough(e4):
    m = e4()
    mock = with_mocks(m)
    spec = full_spec()
    del spec["metadata"]["target"]
    with TestClient(m.app) as c:
        wf, vid = create(c, spec)
        report = c.post(f"/workflows/{wf}/versions/{vid}/validate").json()
        assert "T_NO_TARGET" not in [i["code"] for layer in report["layers"] for i in layer["issues"]]
        sent = []
        real = m.adapters.start
        m.adapters.start = lambda n, ins, ref, ctx=None: (sent.append((ctx or {}).get("target")), real(n, ins, ref, ctx))[1]
        try:
            run(c, m, vid)
        finally:
            m.adapters.start = real
        assert set(sent) == {"churn"} and mock.JOBS   # E2 no longer falls back on its own default target


def test_no_target_anywhere_is_still_reported(e4):
    m = e4()
    with_mocks(m)
    spec = full_spec()
    del spec["metadata"]["target"]
    next(n for n in spec["nodes"] if n["type"] == "data.split")["params"].pop("target")
    with TestClient(m.app) as c:
        wf, vid = create(c, spec)
        report = c.post(f"/workflows/{wf}/versions/{vid}/validate").json()
        assert "T_NO_TARGET" in [i["code"] for layer in report["layers"] for i in layer["issues"]]
