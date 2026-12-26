"""The export lists each artifact once, although the best run and the tested run are also training runs."""
from fastapi.testclient import TestClient

try:
    from test_e4_studio import create, e4, full_spec, run, with_mocks  # noqa: F401  (e4: fixture)
except ImportError:
    from tests.test_e4_studio import create, e4, full_spec, run, with_mocks  # noqa: F401


def test_each_artifact_is_listed_once(e4):
    m = e4()
    with_mocks(m)
    with TestClient(m.app) as c:
        e = run(c, m, create(c, full_spec())[1])
        exp = c.post("/exports", json={"execution_id": e["id"]}).json()["export_id"]
        refs = [a["ref"] for a in c.get(f"/exports/{exp}").json()["artifacts"]]
        assert refs and len(refs) == len(set(refs))
