"""E2 trains on E1's split partitions (GET /splits/{id}/data) and falls back to synthetic data only for unknown splits."""
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "services" / "e2-training-service" / "app"))

from engine import trainer  # noqa: E402

SCHEMA = [{"name": "id", "dtype": "string"}, {"name": "age", "dtype": "int"}, {"name": "spend", "dtype": "float"},
          {"name": "vip", "dtype": "bool"}, {"name": "plan", "dtype": "category"}, {"name": "churn", "dtype": "category"}]
PARTS = {
    "train": "id,age,spend,vip,plan,churn\na,30,10.5,true,x,Yes\nb,40,,false,y,No\nc,50,3.0,true,x,No\n",
    "validation": "id,age,spend,vip,plan,churn\nd,22,1.0,false,y,Yes\n",
    "test": "id,age,spend,vip,plan,churn\ne,61,7.0,true,x,No\nf,33,2.0,false,y,Maybe\n",
}


def fake_e1(url, params=None, timeout=None):
    req = httpx.Request("GET", url)
    if url.endswith("/splits/split_real"):
        return httpx.Response(200, request=req, json={
            "id": "split_real", "dataset_version_id": "dsv1", "split_spec": {"target": "churn"},
            "target_distribution": [{"label": "No"}, {"label": "Yes"}]})
    if url.endswith("/dataset-versions/dsv1"):
        return httpx.Response(200, request=req, json={"schema": SCHEMA})
    if url.endswith("/splits/split_real/data"):
        return httpx.Response(200, request=req, text=PARTS[params["part"]])
    return httpx.Response(404, request=req, json={"code": "NOT_FOUND"})


def test_train_val_test_come_from_e1_with_aligned_columns_and_labels(monkeypatch):
    monkeypatch.setenv("E1_SERVICE_URL", "http://e1")
    monkeypatch.setattr(httpx, "get", fake_e1)
    X_tr, y_tr, X_va, y_va = trainer.load_train_val("split_real", "classification", 42)
    X_te, y_te = trainer.load_test("split_real", "classification", 42)
    assert X_tr.shape == (3, 5) and X_va.shape == (1, 5)  # raw DataFrame preserves all feature columns for packages/prep
    assert y_tr.tolist() == [1, 0, 0] and y_va.tolist() == [1]  # labels from split metadata: No=0, Yes=1
    assert X_te.shape == (1, 5) and y_te.tolist() == [0]  # unknown label "Maybe" dropped

    prep = trainer.build_split_preprocessor(trainer._fetch_split("split_real"), None, "churn")
    X_tr_t = prep.fit_transform(X_tr)
    X_va_t = prep.transform(X_va)
    assert X_tr_t.shape == (3, 3) and X_va_t.shape == (1, 3)  # fallback drops unencoded string/category cols
    assert X_tr_t[1].tolist() == [40.0, 6.75, 0.0]  # missing spend filled with train median only


def test_unknown_split_or_no_e1_falls_back_to_synthetic(monkeypatch):
    monkeypatch.setattr(httpx, "get", fake_e1)
    monkeypatch.delenv("E1_SERVICE_URL", raising=False)
    assert len(trainer.load_train_val("split_real", "classification", 1)[0]) == 140
    monkeypatch.setenv("E1_SERVICE_URL", "http://e1")
    assert len(trainer.load_train_val("split_01", "regression", 1)[0]) == 140
