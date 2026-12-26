"""E1 import of Excel files: the page says « CSV ou XLSX », so an .xlsx must give the same dataset as its CSV."""
from __future__ import annotations

import datetime
import io

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

try:
    from test_microservices import load_service
except ImportError:
    from tests.test_microservices import load_service

HEADER = ["client_id", "age", "income", "city", "active", "since", "churn"]
ROWS = [[i, 20 + i, None if i == 3 else 1000.5 + i, "Fès, Médina" if i % 2 else "Rabat", bool(i % 2),
         datetime.datetime(2026, 1, 1 + i), "yes" if i % 3 else "no"] for i in range(12)]


@pytest.fixture()
def e1(tmp_path, monkeypatch):
    m = load_service("e1-data-service", tmp_path / "e1.db", monkeypatch)
    with TestClient(m.app) as client:
        pid = client.post("/projects", json={"name": "Excel"}).json()["project_id"]
        yield client, pid, tmp_path / "e1_data"


def workbook(rows, second=None) -> bytes:
    wb = Workbook()
    for r in rows:
        wb.active.append(r)
    if second:
        wb.create_sheet("Notes").append(second)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def upload(client, pid, name, content):
    return client.post("/datasets", data={"project_id": pid}, files={"file": (name, content)})


def test_xlsx_gives_its_columns_rows_and_types(e1):
    client, pid, _ = e1
    r = upload(client, pid, "clients.xlsx", workbook([HEADER, *ROWS], second=["une autre feuille"]))
    assert r.status_code == 202, r.text
    v = client.get(f"/dataset-versions/{r.json()['version_id']}").json()
    assert v["name"] == "clients.xlsx" and v["rows"] == 12
    assert {c["name"]: c["dtype"] for c in v["schema"]} == {
        "client_id": "int", "age": "int", "income": "float", "city": "category", "active": "bool",
        "since": "datetime", "churn": "category"}
    rows = client.get(f"/datasets/{r.json()['dataset_id']}/preview").json()["rows"]
    assert rows[3]["income"] is None and rows[1]["city"] == "Fès, Médina" and rows[1]["since"] == "2026-01-02"


def test_a_split_of_an_xlsx_serves_csv_rows_to_the_training_service(e1):
    client, pid, _ = e1
    vid = upload(client, pid, "clients.xlsx", workbook([HEADER, *ROWS])).json()["version_id"]
    s = client.post("/splits", json={"dataset_version_id": vid, "split_spec": {"strategy": "random", "test_ratio": 0.25}})
    lines = client.get(f"/splits/{s.json()['split_id']}/data", params={"part": "test"}).text.splitlines()
    assert lines[0] == ",".join(HEADER) and len(lines) == 1 + 3


def test_unreadable_excel_files_are_refused_and_leave_nothing(e1):
    client, pid, data = e1
    for name, content in (("vide.xlsx", workbook([])), ("abime.xlsx", b"PK\x03\x04" + b"\x00" * 200),
                          ("ancien.xls", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 200)):
        r = upload(client, pid, name, content)
        assert r.status_code == 400 and r.json()["code"] == "INVALID_CSV", (name, r.text)
    assert client.get("/datasets", params={"project_id": pid}).json() == []
    assert list((data / "tmp").iterdir()) == []


def test_csv_import_is_unchanged(e1):
    client, pid, _ = e1
    r = upload(client, pid, "clients.csv", b"a,b\n1,x\n2,y\n")
    assert client.get(f"/dataset-versions/{r.json()['version_id']}").json()["rows"] == 2
