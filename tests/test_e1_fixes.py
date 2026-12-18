"""E1 review fixes: stored file + real partitions, whole-file types, random sample, auth, re-import dedupe."""
import csv
import io

from fastapi.testclient import TestClient

try:
    from test_microservices import assert_api_error, load_service
except ImportError:
    from tests.test_microservices import assert_api_error, load_service


def _csv(header: str, rows) -> bytes:
    return (header + "\n" + "\n".join(rows) + "\n").encode()


def _setup(tmp_path, monkeypatch):
    m = load_service("e1-data-service", tmp_path / "e1.db", monkeypatch)
    return m, TestClient(m.app)


def _import(c, project_id, content, name="d.csv"):
    r = c.post("/datasets", files={"file": (name, content, "text/csv")}, data={"project_id": project_id})
    assert r.status_code == 202, r.text
    return r.json()


def _part(c, split_id, part):
    r = c.get(f"/splits/{split_id}/data", params={"part": part})
    assert r.status_code == 200, r.text
    return list(csv.DictReader(io.StringIO(r.text)))


def test_types_are_checked_on_every_row_and_the_file_is_kept(tmp_path, monkeypatch):
    m, c = _setup(tmp_path, monkeypatch)
    with c:
        p = c.post("/projects", json={"name": "t"}).json()["project_id"]
        rows = [f"{20 + i % 50},basic,{i % 2}" for i in range(1500)] + ["unknown,basic,0"]
        v = _import(c, p, _csv("age,plan,churn", rows))
        ver = c.get(f"/dataset-versions/{v['version_id']}").json()
        assert {x["name"]: x["dtype"] for x in ver["schema"]}["age"] == "string"  # row 1501 is text
        assert ver["rows"] == 1501 and ver["uri"].startswith("file:")
        assert len(list((tmp_path / "e1_data").glob("*.csv"))) == 1
        again = _import(c, p, _csv("age,plan,churn", rows), name="copy.csv")
        assert again["version_id"] == v["version_id"]  # same file, same project: reused


def test_sample_is_random_not_the_first_rows(tmp_path, monkeypatch):
    m, c = _setup(tmp_path, monkeypatch)
    with c:
        p = c.post("/projects", json={"name": "t"}).json()["project_id"]
        rows = ["30,0"] * 1500 + ["30,1"] * 500  # sorted by the target, 75 / 25
        v = _import(c, p, _csv("age,churn", rows))
        prof = c.get(f"/datasets/{v['dataset_id']}/profile").json()
        hist = next(x for x in prof["columns"] if x["name"] == "churn")["histogram"]
        share = hist[-1]["count"] / sum(h["count"] for h in hist)
        assert 0.18 < share < 0.32, share


def test_split_partitions_are_real_disjoint_and_stable(tmp_path, monkeypatch):
    m, c = _setup(tmp_path, monkeypatch)
    with c:
        p = c.post("/projects", json={"name": "t"}).json()["project_id"]
        rows = [f"c{i},{i % 7},{1 if i % 4 == 0 else 0},2024-01-{1 + i % 28:02d},g{i % 10}" for i in range(400)]
        v = _import(c, p, _csv("id,x,churn,day,grp", rows))
        spec = {"target": "churn", "strategy": "stratified", "test_ratio": 0.25, "cv_folds": 1, "val_ratio": 0.2, "seed": 7}
        sid = c.post("/splits", json={"dataset_version_id": v["version_id"], "split_spec": spec}).json()["split_id"]
        s = c.get(f"/splits/{sid}").json()
        parts = {k: _part(c, sid, k) for k in ("train", "validation", "test")}
        assert {k: len(r) for k, r in parts.items()} == s["counts"] and sum(s["counts"].values()) == 400
        ids = [set(r["id"] for r in parts[k]) for k in parts]
        assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])  # no row in two partitions
        assert _part(c, sid, "test") == parts["test"]  # deterministic
        test_share = sum(r["churn"] == "1" for r in parts["test"]) / len(parts["test"])
        assert abs(test_share - 0.25) < 0.02  # stratified on the real file
        assert {d["label"]: d["test"] for d in s["target_distribution"]}["1"] == round(test_share, 3)

        tsid = c.post("/splits", json={"dataset_version_id": v["version_id"], "split_spec": {
            "strategy": "time", "time_column": "day", "test_ratio": 0.2, "cv_folds": 1, "val_ratio": 0.0}}).json()["split_id"]
        train, test = _part(c, tsid, "train"), _part(c, tsid, "test")
        assert max(r["day"] for r in train) <= min(r["day"] for r in test)  # test is the most recent slice

        gsid = c.post("/splits", json={"dataset_version_id": v["version_id"], "split_spec": {
            "strategy": "group", "group_column": "grp", "test_ratio": 0.3, "cv_folds": 5}}).json()["split_id"]
        gtr, gte = {r["grp"] for r in _part(c, gsid, "train")}, {r["grp"] for r in _part(c, gsid, "test")}
        assert gte and not (gtr & gte)  # a group never spans train and test

        assert_api_error(c.get(f"/splits/{sid}/data", params={"part": "all"}), 400)
        seed_split = c.post("/splits", json={"dataset_version_id": "dsv_churn_v1", "split_spec": {"target": "churn"}}).json()["split_id"]
        assert_api_error(c.get(f"/splits/{seed_split}/data"), 409, "DATA_NOT_STORED")  # seed data has no file


def test_login_checks_the_password_and_tokens_are_signed(tmp_path, monkeypatch):
    m, c = _setup(tmp_path, monkeypatch)
    with c:
        first = c.post("/auth/login", json={"email": "Ana@Test.dev", "password": "s3cret"})
        assert first.status_code == 200
        assert_api_error(c.post("/auth/login", json={"email": "ana@test.dev", "password": "wrong"}), 401, "INVALID_CREDENTIALS")
        assert c.post("/auth/login", json={"email": "ana@test.dev", "password": "s3cret"}).status_code == 200
        tokens = first.json()
        assert m.auth.verify(tokens["access_token"], "access")["email"] == "ana@test.dev"
        assert c.post("/auth/refresh", json={"refresh_token": tokens["refresh_token"]}).status_code == 200
        assert_api_error(c.post("/auth/refresh", json={"refresh_token": "garbage"}), 401, "INVALID_TOKEN")
        assert_api_error(c.post("/auth/refresh", json={"refresh_token": tokens["access_token"]}), 401)  # wrong kind
        head, body, sig = tokens["access_token"].split(".")
        forged = f"{head}.{body}.{'A' * len(sig)}"
        p = c.post("/projects", json={"name": "t"}).json()["project_id"]
        assert_api_error(c.delete(f"/projects/{p}", headers={"Authorization": f"Bearer {forged}"}), 401)
        assert c.delete(f"/projects/{p}", headers={"Authorization": f"Bearer {tokens['access_token']}"}).status_code == 204
        assert m.auth.verify_password("s3cret", m.auth.hash_password("s3cret"))


def test_upload_size_is_capped(tmp_path, monkeypatch):
    monkeypatch.setenv("E1_MAX_UPLOAD_MB", "1")
    m, c = _setup(tmp_path, monkeypatch)
    with c:
        p = c.post("/projects", json={"name": "t"}).json()["project_id"]
        big = _csv("a,b", [f"{i},{'x' * 50}" for i in range(30000)])
        r = c.post("/datasets", files={"file": ("big.csv", big, "text/csv")}, data={"project_id": p})
        assert_api_error(r, 413, "FILE_TOO_LARGE")
        assert not list((tmp_path / "e1_data" / "tmp").glob("*"))  # partial file removed


def test_knowledge_endpoint_is_empty_without_tables(tmp_path, monkeypatch):
    _, c = _setup(tmp_path, monkeypatch)
    r = c.get("/knowledge/algorithms")
    assert r.status_code == 200, r.text
    assert r.json() == []
