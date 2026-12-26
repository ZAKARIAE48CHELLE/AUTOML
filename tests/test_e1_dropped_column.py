"""A step on a column that another step drops has no effect: say it."""
try:
    from test_e1_fixes import _csv, _import, _setup
except ImportError:
    from tests.test_e1_fixes import _csv, _import, _setup


def test_a_step_on_a_dropped_column_is_a_warning(tmp_path, monkeypatch):
    m, c = _setup(tmp_path, monkeypatch)
    with c:
        p = c.post("/projects", json={"name": "t"}).json()["project_id"]
        v = _import(c, p, _csv("id,age,churn", [f"{i},{20 + i},{i % 2}" for i in range(40)]))

        def check(*steps):
            r = c.post("/preprocessing/validate", json={"dataset_version_id": v["version_id"], "target": "churn", "spec": {"steps": list(steps)}}).json()
            return r["status"], [(i["code"], i["path"]) for i in r["layers"][0]["issues"]]

        drop, scale = {"type": "drop_columns", "columns": ["id"]}, {"type": "standard_scale", "columns": ["id", "age"]}
        assert check(drop, scale) == ("warning", [("PP_DROPPED_COLUMN_USED", "steps[1].columns")])
        assert check(scale, drop) == ("warning", [("PP_DROPPED_COLUMN_USED", "steps[0].columns")])   # dropped first in any order
        assert check(drop, {**scale, "columns": ["age"]}) == ("ok", [])
