"""WP05 goal parsing: validated structured LLM extraction, regex fallback field by field and on any LLM failure."""
import pytest
from fastapi.testclient import TestClient

from app import goal_parser as gp
from app.llm import FakeLLM
from fakes import DSV, SCHEMA, make_clients

TEXT = "Je veux prédire monthly_charges en moins de 15 min, optimise la MAE"


def test_regex_parser_keeps_its_historical_behaviour():
    g = gp.regex_goal(TEXT, SCHEMA)
    assert g == {"task": "regression", "target": "monthly_charges", "primary_metric": "mae", "max_minutes": 15}
    assert gp.regex_goal("Predict the price", [])["target"] == "price"


def test_valid_llm_extraction_is_used():
    llm = FakeLLM([{"task": "classification", "target": "churn", "primary_metric": "roc_auc", "max_minutes": 30}])
    g = gp.parse("Classe les clients selon churn, je veux la meilleure AUC, 30 minutes maxi", SCHEMA, llm)
    assert g == {"task": "classification", "target": "churn", "primary_metric": "roc_auc", "max_minutes": 30, "parser": "llm"}
    req = llm.requests[0]
    assert req.json_schema["properties"]["task"]["anyOf"][0]["enum"] and "churn (" in req.messages[0]["content"]


def test_the_llm_understands_what_the_regex_misses():
    # "combien va payer" → regression: no keyword the regex knows, so it would guess from the dataset
    text = "Estime combien chaque client va payer par mois (monthly_charges)"
    g = gp.parse(text, SCHEMA, FakeLLM([{"task": "regression", "target": "monthly_charges", "primary_metric": "rmse", "max_minutes": None}]))
    assert (g["task"], g["target"], g["primary_metric"], g["parser"]) == ("regression", "monthly_charges", "rmse", "llm")


@pytest.mark.parametrize("bad,field", [
    ({"task": "regression", "target": "salary", "primary_metric": "mae", "max_minutes": None}, "target"),           # not a column
    ({"task": "regression", "target": "tenure_months", "primary_metric": "mae", "max_minutes": None}, "target"),    # never written
    ({"task": "regression", "target": "monthly_charges", "primary_metric": "roc_auc", "max_minutes": None}, "primary_metric"),  # wrong task
])
def test_fields_that_fail_validation_fall_back_to_the_regex(bad, field):
    g = gp.parse(TEXT, SCHEMA, FakeLLM([bad]))
    assert g["parser"] == "llm" and g[field] == gp.regex_goal(TEXT, SCHEMA)[field]


def test_invalid_output_after_repairs_or_unavailable_llm_uses_the_regex():
    rx = {**gp.regex_goal(TEXT, SCHEMA), "parser": "regex"}
    assert gp.parse(TEXT, SCHEMA, FakeLLM(["pas du json", {"task": "astrology"}])) == rx   # 1 repair, still invalid
    assert gp.parse(TEXT, SCHEMA, FakeLLM(available=False)) == rx
    assert gp.parse(TEXT, SCHEMA, None) == rx


def test_goal_endpoint_uses_the_llm_and_reports_the_parser(monkeypatch):
    import app.main as main
    clients, *_ = make_clients()
    monkeypatch.setattr(main, "E1_SERVICE_URL", "http://e1")
    monkeypatch.setattr(main.httpx, "get", lambda url, timeout: clients.client("E1").get(url.replace("http://e1", "")))
    monkeypatch.setattr(main, "LLM", FakeLLM([{"task": "regression", "target": "monthly_charges", "primary_metric": "mae", "max_minutes": 15}]))
    with TestClient(main.app) as c:
        r = c.post("/assistant/goals/parse", json={"text": TEXT, "dataset_version_id": DSV})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["parsed_by"] == "llm" and body["goal"]["task"] == "regression" and body["goal"]["target"] == "monthly_charges"
        assert body["goal"]["objective"] == {"primary_metric": "mae", "direction": "minimize"}
        assert body["goal"]["constraints"] == ["Durée maximale d'entraînement : 15 minutes"] and body["questions"] == []
        monkeypatch.setattr(main, "LLM", FakeLLM(available=False))
        r = c.post("/assistant/goals/parse", json={"text": TEXT, "dataset_version_id": DSV})
        assert r.json()["parsed_by"] == "regex" and r.json()["goal"]["target"] == "monthly_charges"
