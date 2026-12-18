"""Step 3 tests for `recommend_models`: one dedicated test per ranking rule + E2 outage fail-closed."""
import httpx

from app.agent import Agent
from app.clients import ServiceClients
from app.contracts import contracts
from app.llm import FakeLLM
from app.tools import ToolContext, build_registry, dispatch
from fakes import PROJECT, make_clients


def _call_recommend(**args):
    clients, _, _, _ = make_clients()
    reg = build_registry()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, turn_id="turn_rec")
    inv = dispatch(reg, "recommend_models", args, ctx)
    assert inv["outcome"] == "ok"
    return inv["data"], inv["evidence"]


def test_recommend_rule_small_rows():
    """R-ROWS-SMALL (<1000 rows, e.g. Iris 150 rows): robust baselines boosted, lightgbm/DL demoted."""
    data, ev = _call_recommend(task_type="classification", n_rows=150)
    assert data["found"] is True and data["unavailable"] is False
    assert "R-ROWS-SMALL" in data["applied_rules"]
    ids = [m["model_id"] for m in data["models"]]
    assert len(ids) == 5
    assert "random_forest" in ids[:2] and "xgboost" in ids[:3]
    assert "lightgbm" not in ids and "mlp" not in ids and "tabnet" not in ids
    assert ev[0]["source_id"] == "catalog:recommend:classification"


def test_recommend_rule_medium_rows():
    """R-ROWS-MED (1000..49999 rows): tree/boosting methods prioritized, interpretable baseline kept."""
    base, _ = _call_recommend(task_type="classification")
    data, _ = _call_recommend(task_type="classification", n_rows=10000)
    assert "R-ROWS-MED" in data["applied_rules"]
    ids = [m["model_id"] for m in data["models"]]
    assert ids == ["random_forest", "xgboost", "lightgbm", "gradient_boosting", "logistic_regression"]
    base_scores = {m["model_id"]: m["score"] for m in base["models"]}
    med_scores = {m["model_id"]: m["score"] for m in data["models"]}
    assert med_scores["random_forest"] == base_scores["random_forest"] + 20
    assert med_scores["logistic_regression"] == base_scores["logistic_regression"] + 10


def test_recommend_rule_large_rows():
    """R-ROWS-LARGE (>=50000 rows): fast boosting & linear models top; KNN demoted."""
    data, _ = _call_recommend(task_type="classification", n_rows=100000)
    assert "R-ROWS-LARGE" in data["applied_rules"]
    ids = [m["model_id"] for m in data["models"]]
    assert ids[:2] == ["xgboost", "lightgbm"]
    assert "catboost" in ids and "logistic_regression" in ids
    assert "knn" not in ids


def test_recommend_rule_low_features():
    """R-FEAT-LOW (<=20 features): KNN and random_forest boosted."""
    base, _ = _call_recommend(task_type="classification")
    low, _ = _call_recommend(task_type="classification", n_features=4)
    assert "R-FEAT-LOW" in low["applied_rules"]
    low_scores = {m["model_id"]: m["score"] for m in low["models"]}
    base_scores = {m["model_id"]: m["score"] for m in base["models"]}
    assert low_scores["random_forest"] == base_scores["random_forest"] + 5


def test_recommend_rule_medium_features():
    """R-FEAT-MED (21..50 features, tested at 30): explicit no-adjustment band."""
    base, _ = _call_recommend(task_type="classification")
    med, _ = _call_recommend(task_type="classification", n_features=30)
    assert "R-FEAT-MED" in med["applied_rules"]
    assert [(m["model_id"], m["score"]) for m in med["models"]] == [
        (m["model_id"], m["score"]) for m in base["models"]
    ]


def test_recommend_rule_high_features():
    """R-FEAT-HIGH (>50 features): KNN demoted, regularized linear & boosting boosted."""
    data, _ = _call_recommend(task_type="classification", n_features=80)
    assert "R-FEAT-HIGH" in data["applied_rules"]
    ids = [m["model_id"] for m in data["models"]]
    assert "knn" not in ids
    assert set(ids[:4]) >= {"xgboost", "lightgbm", "logistic_regression"}


def test_recommend_rule_binary_classes():
    """R-CLASS-BINARY (2 classes): logistic_regression boosted as binary baseline."""
    base, _ = _call_recommend(task_type="classification")
    binary, _ = _call_recommend(task_type="classification", n_classes=2)
    assert "R-CLASS-BINARY" in binary["applied_rules"]
    base_lr = next(m["score"] for m in base["models"] if m["model_id"] == "logistic_regression")
    bin_lr = next(m["score"] for m in binary["models"] if m["model_id"] == "logistic_regression")
    assert bin_lr == base_lr + 15


def test_recommend_rule_multiclass():
    """R-CLASS-MULTI (3..20 classes, e.g. Iris = 3): RF, XGBoost, GB, KNN, LR boosted."""
    data, _ = _call_recommend(task_type="classification", n_rows=150, n_features=4, n_classes=3)
    assert set(data["applied_rules"]) == {"R-ROWS-SMALL", "R-FEAT-LOW", "R-CLASS-MULTI"}
    ids = [m["model_id"] for m in data["models"]]
    assert ids == ["random_forest", "xgboost", "logistic_regression", "gradient_boosting", "knn"]
    # Every returned model must come from contracts/E2 and carry exact params_schema hyperparameters
    rf = data["models"][0]
    assert rf["hyperparameters"]["n_estimators"]["default"] == 300
    assert rf["hyperparameters"]["max_depth"]["maximum"] == 64
    assert "adaboost" not in ids


def test_recommend_rule_many_classes():
    """R-CLASS-MANY (>20 classes): boosting & RF boosted, KNN demoted."""
    data, _ = _call_recommend(task_type="classification", n_classes=30)
    assert "R-CLASS-MANY" in data["applied_rules"]
    ids = [m["model_id"] for m in data["models"]]
    assert ids[:3] == ["random_forest", "xgboost", "lightgbm"]
    assert "knn" not in ids


def test_recommend_non_classification_tasks():
    """R-TASK-OTHER: regression, clustering, anomaly_detection, forecasting return catalog-only baselines."""
    reg, _ = _call_recommend(task_type="regression", n_rows=500, n_features=10)
    assert "random_forest" in [m["model_id"] for m in reg["models"]]
    assert "ridge" in [m["model_id"] for m in reg["models"]]

    clu, _ = _call_recommend(task_type="clustering", n_rows=2000)
    assert "R-TASK-OTHER" in clu["applied_rules"]
    assert [m["model_id"] for m in clu["models"]][:2] == ["kmeans", "gaussian_mixture"]

    ano, _ = _call_recommend(task_type="anomaly_detection", n_rows=60000)
    assert "R-TASK-OTHER" in ano["applied_rules"] and "R-ROWS-LARGE" in ano["applied_rules"]
    assert ano["models"][0]["model_id"] == "isolation_forest"
    assert ano["models"][-1]["model_id"] == "one_class_svm"  # demoted for large rows

    fc, _ = _call_recommend(task_type="forecasting")
    assert "R-TASK-OTHER" in fc["applied_rules"]
    assert fc["models"][0]["model_id"] == "seasonal_naive"


def test_recommend_separates_disabled_models():
    """Disabled / gated DL models are excluded from primary models and listed in unavailable_models."""
    def e2_with_disabled(req: httpx.Request) -> httpx.Response:
        items = []
        for m in contracts.MODELS:
            if "classification" in m["task"]:
                item = dict(m)
                item["disabled"] = bool(m.get("deep_learning"))
                items.append(item)
        return httpx.Response(200, json=items)

    clients, _, _, _ = make_clients()
    clients._clients["E2"] = httpx.Client(transport=httpx.MockTransport(e2_with_disabled), base_url="http://e2")
    reg = build_registry()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, turn_id="turn_dis")
    inv = dispatch(reg, "recommend_models", {"task_type": "classification", "n_rows": 150}, ctx)
    data = inv["data"]
    assert all(not m["deep_learning"] for m in data["models"])
    unavail_ids = {m["model_id"] for m in data["unavailable_models"]}
    assert {"mlp", "tabnet"} <= unavail_ids


def test_recommend_e2_unreachable_returns_found_false_and_agent_does_not_guess():
    """When E2 /models/catalog is unreachable, recommend_models returns found=False, unavailable=True (no fallback)."""
    def dead_e2(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"code": "SERVICE_UNAVAILABLE", "message": "E2 down"})

    clients, _, _, _ = make_clients()
    clients._clients["E2"] = httpx.Client(transport=httpx.MockTransport(dead_e2), base_url="http://e2")
    reg = build_registry()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients)

    script = [
        {"action": "call_tool", "tool": "recommend_models", "args": {"task_type": "classification", "n_rows": 150, "n_features": 4, "n_classes": 3}},
        {"action": "answer", "answer": "Je ne peux pas consulter le catalogue de modèles E2 pour le moment."},
    ]
    res = Agent(FakeLLM(script), reg).run("Quels modèles choisir pour Iris ?", ctx)
    assert res.invocations[0]["name"] == "recommend_models"
    assert res.invocations[0]["outcome"] == "ok"
    assert res.invocations[0]["data"]["found"] is False
    assert res.invocations[0]["data"]["unavailable"] is True
    assert res.invocations[0]["data"]["models"] == []
    assert "ne peux pas" in res.answer.lower()


def test_recommend_tie_break_is_deterministic():
    """R-TIE-BREAK: equal scores sort by base priority desc, then model_id asc (Iris 115 -> LR, GB, KNN)."""
    def reversed_e2(req: httpx.Request) -> httpx.Response:
        items = [m for m in reversed(contracts.MODELS) if "classification" in m["task"]]
        return httpx.Response(200, json=items)

    clients, _, _, _ = make_clients()
    clients._clients["E2"] = httpx.Client(transport=httpx.MockTransport(reversed_e2), base_url="http://e2")
    reg = build_registry()
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, turn_id="turn_tie")
    inv = dispatch(reg, "recommend_models",
                   {"task_type": "classification", "n_rows": 150, "n_features": 4, "n_classes": 3}, ctx)
    models = inv["data"]["models"]
    tied = [m for m in models if m["score"] == 115]
    assert [m["model_id"] for m in tied] == ["logistic_regression", "gradient_boosting", "knn"]
