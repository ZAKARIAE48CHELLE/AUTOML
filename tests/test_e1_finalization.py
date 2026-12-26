"""Tests for E1 finalization: split already_exists, stat_tests engine, KB entries, and catalog API."""
from __future__ import annotations

import io
import sys

import pytest
from fastapi.testclient import TestClient
from scipy import stats
from sqlalchemy import text

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service


@pytest.fixture()
def e1(tmp_path, monkeypatch):
    m = load_service("e1-data-service", tmp_path / "e1.db", monkeypatch)
    with TestClient(m.app) as client:
        yield m, client


def _create_project_and_dataset(client):
    p = client.post("/projects", json={"name": "E1 Finalization Test"})
    assert p.status_code == 201
    project_id = p.json()["project_id"]

    csv_data = (
        "age,tenure,monthly_charges,churn\n"
        "25,1,50.5,1\n"
        "30,2,55.0,0\n"
        "35,3,60.2,0\n"
        "40,4,65.8,1\n"
        "45,5,70.1,0\n"
        "50,6,75.4,1\n"
        "55,7,80.0,0\n"
        "60,8,85.3,1\n"
        "28,2,52.0,0\n"
        "33,3,58.5,1\n"
        "38,4,63.0,0\n"
        "43,5,68.2,0\n"
        "48,6,73.9,1\n"
        "53,7,78.1,0\n"
        "58,8,83.4,1\n"
    ).encode("utf-8")

    res = client.post(
        "/datasets",
        data={"project_id": project_id},
        files={"file": ("churn_test.csv", io.BytesIO(csv_data), "text/csv")},
    )
    assert res.status_code == 202
    return res.json()["dataset_id"], res.json()["version_id"]


def test_split_already_exists_detection(e1):
    m, client = e1
    _, version_id = _create_project_and_dataset(client)
    payload = {
        "dataset_version_id": version_id,
        "split_spec": {
            "strategy": "stratified",
            "test_ratio": 0.2,
            "cv_folds": 5,
            "seed": 42,
            "target": "churn",
        },
    }
    r1 = client.post("/splits", json=payload)
    assert r1.status_code == 201
    b1 = r1.json()
    assert b1["success"] is True
    assert b1["already_exists"] is False

    # Identical request -> reused
    r2 = client.post("/splits", json=payload)
    assert r2.status_code == 201
    b2 = r2.json()
    assert b2["success"] is True
    assert b2["already_exists"] is True
    assert b2["split_id"] == b1["split_id"]
    assert b2["checksum"] == b1["checksum"]

    # Different seed -> new split
    payload["split_spec"]["seed"] = 99
    r3 = client.post("/splits", json=payload)
    assert r3.status_code == 201
    b3 = r3.json()
    assert b3["success"] is True
    assert b3["already_exists"] is False
    assert b3["split_id"] != b1["split_id"]
    assert b3["checksum"] != b1["checksum"]


def test_split_outside_the_contract_bounds_is_refused(e1):
    """The form allows a test share of 0.05-0.5 and 1-10 folds: the API must not create a split outside of that."""
    m, client = e1
    _, version_id = _create_project_and_dataset(client)
    base = {"strategy": "stratified", "test_ratio": 0.2, "cv_folds": 5, "seed": 42, "target": "churn"}
    for bad in ({"test_ratio": 0.9}, {"test_ratio": 0.01}, {"cv_folds": 11}):
        r = client.post("/splits", json={"dataset_version_id": version_id, "split_spec": {**base, **bad}})
        assert r.status_code == 400 and r.json()["code"] == "SPLIT_INVALID", r.text
        assert r.json()["details"]["field"] in bad
    assert client.get("/splits", params={"dataset_version_id": version_id}).json() == []
    edge = {"dataset_version_id": version_id, "split_spec": {**base, "test_ratio": 0.5, "cv_folds": 1}}
    assert client.post("/splits", json=edge).status_code == 201  # the bounds themselves are accepted


def test_split_saved_before_the_bounds_can_still_be_listed(e1):
    m, client = e1
    _, version_id = _create_project_and_dataset(client)
    with sys.modules["app.database"].SessionLocal() as db:
        db.add(m.SplitModel(id="split_old", dataset_version_id=version_id, checksum="sha256:old", target_distribution=[],
                            split_spec={"strategy": "random", "test_ratio": 0.9, "cv_folds": 5, "seed": 42},
                            counts={"train": 1, "validation": 1, "test": 13}))
        db.commit()
    assert [s["id"] for s in client.get("/splits", params={"dataset_version_id": version_id}).json()] == ["split_old"]


def test_stat_tests_catalog_endpoint(e1):
    m, client = e1
    for path in ("/api/v1/stat-tests", "/stat-tests"):
        r = client.get(path)
        assert r.status_code == 200
        body = r.json()
        assert body["success"] is True
        assert body["total"] == len(body["tests"])
        assert body["total"] >= 5

        ids = [t["id"] for t in body["tests"]]
        assert len(ids) == len(set(ids))
        for t in body["tests"]:
            assert t["executable"] is True
            assert t["id"] in m.stat_tests_pairs.STAT_TESTS_BY_ID
            assert callable(m.stat_tests_pairs.STAT_TESTS_BY_ID[t["id"]]["fn"])
        assert "mann_whitney_u" in ids
        assert "wilcoxon" in ids


def test_mann_whitney_u_matches_scipy(e1):
    m, client = e1
    a = [10, 12, 14, 15, 18, 20]
    b = [8, 9, 11, 13, 14, 16]
    res = m.stat_tests_pairs.run_stat_test("mann_whitney_u", a, b, params={"alternative": "two-sided", "method": "exact"})
    expected = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact")
    assert res["statistic"] == pytest.approx(float(expected.statistic), abs=1e-6)
    assert res["p_value"] == pytest.approx(float(expected.pvalue), abs=1e-10)
    assert res["sample_sizes"]["group_a"] == 6
    assert res["sample_sizes"]["group_b"] == 6
    assert any("ex æquo" in w for w in res["warnings"])


def test_wilcoxon_matches_scipy_and_handles_zeros(e1):
    m, client = e1
    before = [10, 12, 14, 15, 18, 20, 22]
    after = [10, 14, 17, 18, 21, 25, 24]
    res = m.stat_tests_pairs.run_stat_test("wilcoxon", before, after, params={"zero_method": "wilcox", "alternative": "two-sided"})
    expected = stats.wilcoxon(before, after, zero_method="wilcox", alternative="two-sided")
    assert res["statistic"] == pytest.approx(float(expected.statistic), abs=1e-6)
    assert res["p_value"] == pytest.approx(float(expected.pvalue), abs=1e-10)
    assert res["sample_sizes"]["zero_diffs"] == 1
    assert any("nulle" in w for w in res["warnings"])


def test_stat_test_run_endpoint_dataset_and_manual(e1):
    m, client = e1
    _, version_id = _create_project_and_dataset(client)

    # Pearson on dataset columns
    r = client.post(
        "/api/v1/stat-tests/run",
        json={
            "test_id": "pearson",
            "dataset_version_id": version_id,
            "column_x": "tenure",
            "column_y": "monthly_charges",
            "alpha": 0.05,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert body["decision"] == "Reject H0"
    assert body["statistic"] > 0.9

    # Mann-Whitney U manual
    r_mw = client.post(
        "/api/v1/stat-tests/run",
        json={
            "test_id": "mann_whitney_u",
            "x": [1, 2, 3, 4],
            "y": [10, 11, 12, 13],
            "params": {"alternative": "two-sided"},
        },
    )
    assert r_mw.status_code == 200
    assert r_mw.json()["decision"] == "Reject H0"

    # Unknown test -> 404
    r_bad = client.post("/api/v1/stat-tests/run", json={"test_id": "nonexistent", "x": [1, 2], "y": [3, 4]})
    assert r_bad.status_code == 404


def test_builtin_kb_contains_mann_whitney_and_wilcoxon(e1):
    m, client = e1
    assert client.get("/knowledge/algorithms").json() == []  # knowledge base not loaded: stays empty
    with m.get_db.__globals__["engine"].begin() as conn:
        conn.execute(text(f"CREATE TABLE algorithms ({', '.join(m.knowledge.ALGO_COLS)})"))
    mw, wx = client.get("/knowledge/algorithms").json()
    assert "U_1" in mw["formula"] and "indépendants" in mw["assumptions"]
    assert "W^+" in wx["formula"] and "appariées" in wx["assumptions"]
    assert mw["test_cases"] == wx["test_cases"] == []


def test_preview_rows_are_opt_in(e1):
    """The assistant (E3) previews specs too: raw rows are returned only when the UI asks for them."""
    _, client = e1
    _, version_id = _create_project_and_dataset(client)
    spec = client.post("/preprocessing/specs", json={"dataset_version_id": version_id, "spec": {
        "steps": [{"type": "drop_columns", "columns": ["age"]}]}}).json()["spec_id"]
    assert "preview_rows_after" not in client.post(f"/preprocessing/specs/{spec}/preview", json={}).json()
    body = client.post(f"/preprocessing/specs/{spec}/preview", json={"include_rows": True}).json()
    assert "age" in body["preview_rows_before"][0] and "age" not in body["preview_rows_after"][0]


def test_catalog_helper(e1):
    m, client = e1
    tests = m.stat_tests_pairs.list_stat_tests()
    assert all("fn" not in t for t in tests)
