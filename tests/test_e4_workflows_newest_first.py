"""GET /workflows: newest first."""
from fastapi.testclient import TestClient

try:
    from test_e4_studio import create, e4, full_spec, run, with_mocks  # noqa: F401  (e4: fixture)
except ImportError:
    from tests.test_e4_studio import create, e4, full_spec, run, with_mocks  # noqa: F401


def test_workflows_come_newest_first(e4):
    m = e4()
    with_mocks(m)
    with TestClient(m.app) as c:
        ids = [create(c, full_spec())[0] for _ in range(3)]
        assert [w["id"] for w in c.get("/workflows", params={"project_id": "p_churn"}).json()][:3] == ids[::-1]
