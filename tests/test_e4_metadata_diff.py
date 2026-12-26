"""The comparison of two versions shows what changed in the pipeline itself (target, metric, options), not only in its blocks."""
import copy

from fastapi.testclient import TestClient

try:
    from test_e4_studio import create, e4, full_spec, with_mocks  # noqa: F401  (e4: fixture)
except ImportError:
    from tests.test_e4_studio import create, e4, full_spec, with_mocks  # noqa: F401


def test_a_change_of_the_pipeline_is_listed(e4):
    m = e4()
    with_mocks(m)
    spec = full_spec()
    with TestClient(m.app) as c:
        wf, v1 = create(c, spec)
        other = copy.deepcopy(spec)
        other["metadata"].update(target="tenure", origin="ai")
        r = c.post(f"/workflows/{wf}/versions", json={"spec": other, "parent_version_id": v1, "origin": "human"})
        assert r.status_code == 201, r.text
        d = c.get(f"/workflows/{wf}/versions/{r.json()['version_id']}/diff", params={"against": v1}).json()
        assert d["metadata_changed"] == [{"path": "target", "before": "churn", "after": "tenure"}]
        assert not (d["nodes_changed"] or d["nodes_added"] or d["edges_added"])
