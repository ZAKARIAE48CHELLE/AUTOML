"""The split errors speak of the column to choose, not of the internal field."""
try:
    from test_e1_fixes import _csv, _import, _setup
except ImportError:
    from tests.test_e1_fixes import _csv, _import, _setup


def test_split_errors_do_not_name_internal_fields(tmp_path, monkeypatch):
    m, c = _setup(tmp_path, monkeypatch)
    with c:
        p = c.post("/projects", json={"name": "t"}).json()["project_id"]
        v = _import(c, p, _csv("age,churn", [f"{i},{i % 2}" for i in range(40)]))
        for strategy, words in (("group", "colonne de groupe"), ("time", "colonne temporelle")):
            r = c.post("/splits", json={"dataset_version_id": v["version_id"], "split_spec": {"strategy": strategy, "test_ratio": 0.2}})
            assert r.status_code == 400 and words in r.json()["message"] and "_column" not in r.json()["message"]
