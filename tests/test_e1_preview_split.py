"""Preprocessing preview with a chosen split: computed on the split's training rows, not on every row."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service


@pytest.fixture()
def data(tmp_path, monkeypatch):
    m = load_service("e1-data-service", tmp_path / "e1.db", monkeypatch)
    with TestClient(m.app) as c:
        pid = c.post("/projects", json={"name": "Preview"}).json()["project_id"]
        # 40 days; a time split keeps the last 10 for the test, and the missing incomes are only there
        rows = "".join(f"2026-01-{d:02d},{'' if d > 30 else d},{'new' if d > 30 else 'ab'[d % 2]}\n" if d <= 31 else
                       f"2026-02-{d - 31:02d},,new\n" for d in range(1, 41))
        vid = c.post("/datasets", data={"project_id": pid}, files={"file": ("d.csv", "day,income,city\n" + rows)}).json()["version_id"]
        spec = c.post("/preprocessing/specs", json={"dataset_version_id": vid, "spec": {"steps": [{"type": "onehot", "columns": ["city"]}]}}).json()
        split = c.post("/splits", json={"dataset_version_id": vid, "split_spec": {"strategy": "time", "time_column": "day", "test_ratio": 0.25}}).json()
        yield c, spec["spec_id"], split["split_id"]


def test_preview_uses_the_training_rows_of_the_split(data):
    c, spec_id, split_id = data
    p = c.post(f"/preprocessing/specs/{spec_id}/preview", json={"split_id": split_id, "include_rows": True}).json()
    assert p["missing_before"] == []                 # the missing incomes are all in the test rows
    assert p["columns_after"] == 3 - 1 + 2           # city: a and b, "new" is never seen in training
    assert p["sample"].startswith("30 lignes d'entraînement")
    assert all(r["city"] in ("a", "b") for r in p["preview_rows_before"])


def test_preview_without_a_split_still_uses_the_sample(data):
    c, spec_id, _ = data
    p = c.post(f"/preprocessing/specs/{spec_id}/preview", json={}).json()
    assert p["missing_before"] == [{"column": "income", "pct": 25.0}] and p["columns_after"] == 3 - 1 + 3
    assert p["sample"] == "40 lignes d'échantillon"
