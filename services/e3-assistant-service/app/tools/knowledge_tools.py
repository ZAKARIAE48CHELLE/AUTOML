"""L0 read-only knowledge RAG and model-catalog recommendation tools.

Strictly for conceptual questions (statistical tests, assumptions, methodology, platform behavior)
and DB-grounded model/hyperparameter recommendations. Never mutates state and never executes actions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from .. import admin_catalog
from ..clients import ServiceError
from ..contracts import contracts
from ..knowledge_rag import KNOWLEDGE_MAX_PER_DOC, KNOWLEDGE_TOP_K, KnowledgeRAG
from .read_tools import ev, resolve_dsv
from .registry import Registry, Tool, ToolContext, ToolResult

KnowledgeKind = Literal["all", "documents", "algorithms", "test_cases"]
TaskName = Literal[tuple(contracts.TASKS)]  # type: ignore[valid-type]

TOP_MODELS = 5

# Base priority lists per task (documented in docs/collaboration-phases/08-knowledge-rag.md §4 Step 3).
# Applied ONLY to available models returned by E2's live GET /models/catalog.
BASE_PRIORITY: Dict[str, List[str]] = {
    "classification": [
        "random_forest", "xgboost", "lightgbm", "logistic_regression",
        "gradient_boosting", "catboost", "knn", "autogluon_tabular", "mlp", "tabnet",
    ],
    "regression": [
        "random_forest", "xgboost", "lightgbm", "ridge",
        "gradient_boosting", "catboost", "linear_regression", "knn", "autogluon_tabular", "mlp", "tabnet",
    ],
    "clustering": ["kmeans", "gaussian_mixture", "agglomerative", "dbscan"],
    "anomaly_detection": ["isolation_forest", "local_outlier_factor", "one_class_svm"],
    "forecasting": ["seasonal_naive", "exponential_smoothing", "arima", "gbm_lag_regressor"],
    "text_classification": ["logistic_regression", "tfidf_linear", "distilbert_finetune"],
    "image_classification": ["hog_svm", "resnet18_transfer", "efficientnet_transfer"],
    "recommendation": ["item_knn", "als", "ncf"],
}

_RATIONALES: Dict[str, str] = {
    "R-ROWS-SMALL": "Petit jeu de données (< 1 000 lignes) : privilégie des modèles robustes à faible variance ; évite les modèles lourds sujets au surapprentissage.",
    "R-ROWS-MED": "Taille intermédiaire (1 000–50 000 lignes) : les méthodes d'arbres/boosting offrent le meilleur compromis précision/vitesse.",
    "R-ROWS-LARGE": "Grand jeu de données (≥ 50 000 lignes) : privilégie le boosting rapide et les modèles linéaires ; KNN/SVM à noyau deviennent lents.",
    "R-FEAT-LOW": "Faible dimension (≤ 20 variables) : les méthodes de voisinage (KNN) et d'arbres restent bien calibrées.",
    "R-FEAT-MED": "Dimension modérée (21–50 variables) : aucun ajustement spécifique nécessaire.",
    "R-FEAT-HIGH": "Haute dimension (> 50 variables) : évite KNN (fléau de la dimension) ; privilégie les modèles régularisés ou le boosting.",
    "R-CLASS-BINARY": "Classification binaire (2 classes) : la régression logistique est une référence interprétable directe.",
    "R-CLASS-MULTI": "Classification multiclasse (3–20 classes) : forêts aléatoires, boosting et KNN gèrent naturellement plusieurs classes.",
    "R-CLASS-MANY": "Nombreuses classes (> 20) : privilégie le boosting et les forêts aléatoires.",
    "R-TASK-OTHER": "Classement de référence pour ce type de tâche à partir du catalogue E2.",
}


class SearchKnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2, max_length=300, description="Question ou notion à rechercher dans la base de connaissances E1.")
    kind: KnowledgeKind = Field("all", description="Type de source : all, documents, algorithms ou test_cases.")


class RecommendModelsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_type: TaskName = Field(description="Type de tâche (classification, regression, clustering, anomaly_detection, forecasting…).")
    n_rows: Optional[int] = Field(None, ge=1, description="Nombre de lignes du dataset (optionnel).")
    n_features: Optional[int] = Field(None, ge=1, description="Nombre de variables explicatives (optionnel).")
    n_classes: Optional[int] = Field(None, ge=2, description="Nombre de classes de la cible pour la classification (optionnel).")


def _extract_hyperparameters(model_spec: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    props = ((model_spec.get("params_schema") or {}).get("properties") or {})
    keep = ("type", "title", "default", "minimum", "maximum", "enum")
    return {
        name: {k: spec[k] for k in keep if k in spec}
        for name, spec in props.items()
        if isinstance(spec, dict)
    }


def _score_model(model: Dict[str, Any], task_type: str, n_rows: Optional[int],
                 n_features: Optional[int], n_classes: Optional[int]) -> Tuple[int, int, List[str]]:
    mid = model["id"]
    is_dl = bool(model.get("deep_learning"))
    order = BASE_PRIORITY.get(task_type) or []
    base_score = (100 - 5 * order.index(mid)) if mid in order else 50
    score = base_score
    rules: List[str] = []

    if task_type not in ("classification", "regression"):
        rules.append("R-TASK-OTHER")

    # By n_rows
    if n_rows is not None:
        if n_rows < 1000:
            rules.append("R-ROWS-SMALL")
            if mid in ("logistic_regression", "ridge", "linear_regression", "random_forest", "knn", "gradient_boosting", "xgboost"):
                score += 20
            elif mid == "lightgbm":
                score -= 10
            elif mid == "autogluon_tabular":
                score -= 25
            if is_dl:
                score -= 30
        elif n_rows < 50000:
            rules.append("R-ROWS-MED")
            if mid in ("random_forest", "xgboost", "lightgbm", "catboost", "gradient_boosting"):
                score += 20
            elif mid in ("logistic_regression", "ridge"):
                score += 10
        else:
            rules.append("R-ROWS-LARGE")
            if mid in ("lightgbm", "xgboost", "catboost"):
                score += 25
            elif mid in ("logistic_regression", "ridge", "linear_regression"):
                score += 15
            elif mid == "knn":
                score -= 35
            elif mid == "one_class_svm":
                score -= 30

    # By n_features
    if n_features is not None:
        if n_features <= 20:
            rules.append("R-FEAT-LOW")
            if mid == "knn":
                score += 10
            elif mid == "random_forest":
                score += 5
        elif n_features <= 50:
            rules.append("R-FEAT-MED")  # explicit no-adjustment band (21–50 features)
        else:
            rules.append("R-FEAT-HIGH")
            if mid == "knn":
                score -= 30
            elif mid in ("lightgbm", "xgboost", "catboost", "logistic_regression", "ridge"):
                score += 15

    # By n_classes (classification only)
    if task_type == "classification" and n_classes is not None:
        if n_classes == 2:
            rules.append("R-CLASS-BINARY")
            if mid == "logistic_regression":
                score += 15
        elif n_classes <= 20:
            rules.append("R-CLASS-MULTI")
            if mid in ("random_forest", "xgboost", "gradient_boosting", "knn"):
                score += 15
            elif mid == "logistic_regression":
                score += 10
        else:
            rules.append("R-CLASS-MANY")
            if mid in ("lightgbm", "xgboost", "catboost", "random_forest"):
                score += 20
            elif mid == "knn":
                score -= 20

    return score, base_score, rules


def _real_size(a: RecommendModelsArgs, ctx: ToolContext) -> RecommendModelsArgs:
    """Dataset size from the dataset in context, else only the numbers the user wrote: live, the model passed
    n_rows=10000, n_features=50, n_classes=3 for no dataset, and the answer described that dataset as real."""
    if ctx.user_text is None:   # called outside a conversation (API, tests): nothing to check against
        return a
    said = ctx.user_text.replace(" ", "")
    size = {k: v for k, v in (("n_rows", a.n_rows), ("n_features", a.n_features), ("n_classes", a.n_classes))
            if v is not None and str(v) in said}
    if ctx.dataset_version_id:
        try:
            v = resolve_dsv(None, ctx)
            p = ctx.clients.dataset_profile(v["dataset_id"], v["id"])
            size.update(n_rows=p.get("rows"), n_features=max(len(p.get("columns") or []) - 1, 1))
        except Exception:   # noqa: BLE001 - no profile: keep only what the user said
            pass
    return a.model_copy(update={k: size.get(k) for k in ("n_rows", "n_features", "n_classes")})


def recommend_models(a: RecommendModelsArgs, ctx: ToolContext) -> ToolResult:
    a = _real_size(a, ctx)
    try:
        catalog = ctx.clients.model_catalog(a.task_type)
    except Exception as e:
        return ToolResult(
            {
                "found": False,
                "unavailable": True,
                "reason": str(e),
                "task_type": a.task_type,
                "models": [],
                "message": "Le catalogue de modèles E2 est temporairement indisponible. "
                           "Dis à l'utilisateur que tu ne peux pas vérifier pour le moment et ne recommande aucun modèle de mémoire.",
            },
            [ev("rule", f"catalog:unavailable:{a.task_type}", "Catalogue E2 indisponible")],
        )

    available = [m for m in catalog if not m.get("disabled")]
    unavailable_models = [
        {
            "model_id": m["id"],
            "label": m.get("label"),
            "family": m.get("family"),
            "deep_learning": bool(m.get("deep_learning")),
            "reason": "Porte G-DL fermée ou dépendance absente dans E2" if m.get("deep_learning") else "Indisponible dans E2",
        }
        for m in catalog if m.get("disabled")
    ]

    ranked: List[Tuple[int, int, Dict[str, Any], List[str]]] = []
    for m in available:
        sc, base_sc, rules = _score_model(m, a.task_type, a.n_rows, a.n_features, a.n_classes)
        ranked.append((sc, base_sc, m, rules))
    # Explicit deterministic tie-break (R-TIE-BREAK): score desc, base_score desc, model_id asc.
    ranked.sort(key=lambda x: (-x[0], -x[1], x[2]["id"]))

    top = ranked[:TOP_MODELS]
    recommended = []
    applied_rules: List[str] = []
    for sc, _, m, rules in top:
        for r in rules:
            if r not in applied_rules:
                applied_rules.append(r)
        recommended.append({
            "model_id": m["id"],
            "label": m.get("label"),
            "family": m.get("family"),
            "score": sc,
            "trainable_by_e2": True,
            "deep_learning": bool(m.get("deep_learning")),
            "applied_rules": rules,
            "rationale": " ".join(_RATIONALES[r] for r in rules if r in _RATIONALES),
            "hyperparameters": _extract_hyperparameters(m),
        })

    # Optional: custom admin models for this task (best-effort, clearly marked trainable_by_e2=False)
    custom_models: List[Dict[str, Any]] = []
    try:
        cat = admin_catalog.sync(ctx.clients)
        for cm in cat.get("models") or []:
            if a.task_type in (cm.get("task") or []):
                custom_models.append({
                    "model_id": cm.get("id"),
                    "label": cm.get("label"),
                    "family": cm.get("family"),
                    "trainable_by_e2": False,
                    "hyperparameters": _extract_hyperparameters(cm),
                })
    except Exception:
        pass

    data: Dict[str, Any] = {
        "found": bool(recommended),
        "unavailable": False,
        "task_type": a.task_type,
        "n_rows": a.n_rows,
        "n_features": a.n_features,
        "n_classes": a.n_classes,
        "applied_rules": applied_rules,
        "n_recommended": len(recommended),
        "models": recommended,
        "unavailable_models": unavailable_models,
        "custom_models": custom_models,
    }
    names = ", ".join(m["model_id"] for m in recommended)
    return ToolResult(
        data,
        [ev("rule", f"catalog:recommend:{a.task_type}", f"Recommandation E2 ({a.task_type}) : {names or 'aucun modèle disponible'}")],
    )


def _make_search_handler(default_rag: Optional[KnowledgeRAG]):
    def search_knowledge(a: SearchKnowledgeArgs, ctx: ToolContext) -> ToolResult:
        rag = ctx.knowledge_rag if ctx.knowledge_rag is not None else default_rag
        if rag is None:
            rag = KnowledgeRAG(None)
        res = rag.search(a.query, kind=a.kind, top_k=KNOWLEDGE_TOP_K, max_per_doc=KNOWLEDGE_MAX_PER_DOC)
        if res.get("unavailable"):
            return ToolResult(
                {
                    "found": False,
                    "unavailable": True,
                    "reason": res.get("reason"),
                    "chunks": [],
                    "message": "La base de connaissances E1 est temporairement indisponible. "
                               "Dis à l'utilisateur que tu ne peux pas vérifier pour le moment et ne réponds pas de mémoire.",
                },
                [ev("rule", "kb:unavailable", "Base de connaissances E1 indisponible")],
            )
        chunks = res.get("chunks") or []
        if not res.get("found") or not chunks:
            return ToolResult(
                {
                    "found": False,
                    "unavailable": False,
                    "chunks": [],
                    "message": "Aucune entrée pertinente dans la base de connaissances. "
                               "Dis à l'utilisateur que tu n'as pas cette information dans ta base de connaissances.",
                },
                [ev("rule", "kb:empty", f"Aucun résultat dans la base de connaissances pour « {a.query[:60]} »")],
            )
        evidence = [ev("rule", f"kb:{c['citation']}", f"{c['name']} (score {c['score']})") for c in chunks]
        return ToolResult(
            {"found": True, "unavailable": False, "n_chunks": len(chunks), "chunks": chunks},
            evidence,
        )

    return search_knowledge


def register_knowledge_tools(reg: Registry, default_rag: Optional[KnowledgeRAG] = None) -> None:
    reg.add(Tool(
        "search_knowledge",
        "Recherche hybride (cosinus + BM25) en lecture seule dans la base de connaissances E1 (documents, algorithmes, "
        "tests statistiques, hypothèses, limites, ou vérification d'un modèle inconnu). Max 2 appels par tour ; jamais pour agir.",
        SearchKnowledgeArgs,
        "L0",
        "E3",
        _make_search_handler(default_rag),
    ))
    reg.add(Tool(
        "recommend_models",
        "À appeler EN PREMIER pour toute question « quel modèle choisir / quels modèles recommandes-tu ». "
        "Recommande des modèles et leurs hyperparamètres exacts uniquement depuis le catalogue E2 selon la tâche, "
        "le nombre de lignes, de variables et de classes. Lecture seule.",
        RecommendModelsArgs,
        "L0",
        "E2",
        recommend_models,
    ))
