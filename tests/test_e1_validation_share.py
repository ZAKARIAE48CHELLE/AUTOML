"""A split with one fold and no validation share uses the default of the data.split contract (0.2)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service


@pytest.fixture()
def split(tmp_path, monkeypatch):
    m = load_service("e1-data-service", tmp_path / "e1.db", monkeypatch)
    with TestClient(m.app) as c:
        pid = c.post("/projects", json={"name": "Validation"}).json()["project_id"]
        rows = "".join(f"{i},{i * 2}\n" for i in range(240))
        vid = c.post("/datasets", data={"project_id": pid}, files={"file": ("d.csv", "a,b\n" + rows)}).json()["version_id"]

        def create(**spec):
            sid = c.post("/splits", json={"dataset_version_id": vid, "split_spec": {"strategy": "random", "test_ratio": 0.2, **spec}}).json()["split_id"]
            return c.get(f"/splits/{sid}").json()
        yield create


def test_one_fold_without_a_share_uses_the_contract_default(split):
    s = split(cv_folds=1)
    assert s["split_spec"]["val_ratio"] == 0.2 and s["counts"] == {"train": 154, "validation": 38, "test": 48}


def test_a_typed_share_is_kept_and_several_folds_keep_their_saved_spec(split):
    assert split(cv_folds=1, val_ratio=0.3)["split_spec"]["val_ratio"] == 0.3
    assert split(cv_folds=1, val_ratio=0)["counts"]["validation"] == 0
    assert split(cv_folds=5)["split_spec"]["val_ratio"] == 0.1  # part of the checksum of the splits already saved
