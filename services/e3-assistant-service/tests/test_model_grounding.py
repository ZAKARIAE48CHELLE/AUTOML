"""Step 4 tests for normalized model & hyperparameter grounding in agent.py (max_repairs=2, negation-safe)."""
from app.agent import Agent, normalize_model_name, ungrounded_hyperparams, ungrounded_models
from app.knowledge_rag import KnowledgeRAG
from app.llm import FakeLLM
from app.tools import ToolContext, build_registry
from fakes import PROJECT, make_clients
from test_knowledge_rag import BOW_MIN, _clear_model, bow


def call(tool, **args):
    return {"action": "call_tool", "tool": tool, "args": args}


def answer(text):
    return {"action": "answer", "answer": text}


def _run(script, text="Quels modèles recommandes-tu ?", knowledge_rag=None):
    clients, _, _, _ = make_clients()
    reg = build_registry(knowledge_rag)
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, knowledge_rag=knowledge_rag)
    llm = FakeLLM(script)
    return Agent(llm, reg).run(text, ctx), llm


def test_normalize_model_name_aliases_and_svm_separation():
    assert normalize_model_name("XGBoost") == "xgboost"
    assert normalize_model_name("xgboost") == "xgboost"
    assert normalize_model_name("Random Forest") == "random_forest"
    assert normalize_model_name("random_forest") == "random_forest"
    assert normalize_model_name("Forêt aléatoire") == "random_forest"
    assert normalize_model_name("k plus proches voisins") == "knn"
    # SVM / SVC must stay strictly separate from one_class_svm
    assert normalize_model_name("SVM") == "svm"
    assert normalize_model_name("SVC") == "svm"
    assert normalize_model_name("one_class_svm") == "one_class_svm"
    assert normalize_model_name("SVM à une classe") == "one_class_svm"
    assert normalize_model_name("SVM") != normalize_model_name("one_class_svm")


def test_valid_model_and_hyperparameter_from_recommend_models_passes():
    r, _ = _run([
        call("recommend_models", task_type="classification", n_rows=150, n_features=4, n_classes=3),
        answer("Pour Iris, je recommande Random Forest (n_estimators=300, max_depth=10) et XGBoost (learning_rate=0.1)."),
    ])
    assert r.grounded and not r.fallback_used
    assert r.hallucinated_models == [] and r.hallucinated_params == []
    assert "Random Forest" in r.answer and "max_depth=10" in r.answer


def test_invented_model_is_caught_repaired_or_replaced_after_two_retries():
    # Persistent hallucination of Extra Trees (known, not in E2 catalog) -> repaired twice, then cause-specific not-trainable fallback
    r, llm = _run([
        call("recommend_models", task_type="classification", n_rows=150, n_features=4, n_classes=3),
        answer("Utilise Extra Trees pour ce dataset."),
        answer("Je recommande Extra Trees."),
        answer("Essaie Extra Trees."),
    ])
    assert r.hallucinated_models == ["extra_trees"] and r.fallback_used
    assert "extra_trees n'est pas entraînable dans E2 actuellement" in r.answer
    repairs = [m["content"] for m in llm.requests[-1].messages if "Réponse non fondée" in m["content"]]
    assert len(repairs) == 2

    # Truly invented unknown model -> "non vérifié" fallback
    r_inv, _ = _run([
        call("recommend_models", task_type="classification", n_rows=150, n_features=4, n_classes=3),
        answer("Utilise SuperTurboBoost."),
        answer("Utilise SuperTurboBoost."),
        answer("Utilise SuperTurboBoost."),
    ])
    assert r_inv.fallback_used and "non vérifié" in r_inv.answer.lower()

    # Self-correction after 1 repair succeeds
    r2, _ = _run([
        call("recommend_models", task_type="classification", n_rows=150, n_features=4, n_classes=3),
        answer("Utilise AdaBoost."),
        answer("Je recommande Random Forest (n_estimators=300) et XGBoost."),
    ])
    assert r2.grounded and not r2.fallback_used and "Random Forest" in r2.answer


def test_svm_is_not_grounded_by_one_class_svm():
    assert ungrounded_models("Essaie SVM pour la classification.", '{"model_id": "one_class_svm"}') == ["svm"]
    assert ungrounded_models("Utilise one_class_svm pour les anomalies.", '{"model_id": "one_class_svm"}') == []


def test_negated_out_of_catalog_model_is_allowed():
    assert ungrounded_models("AdaBoost n'est pas dans le catalogue E2.", '{"model_id": "random_forest"}') == []
    assert ungrounded_models("Je ne recommande pas AdaBoost ici.", '{"model_id": "random_forest"}') == []
    # Exact phrase produced live by qwen3.5:4b for rag_unknown_model (with bold markdown around model name):
    live_phrase = "Le modèle **QuantumBoostX** n'existe pas dans le catalogue des modèles de la plateforme."
    assert ungrounded_models(live_phrase, '{"model_id": "random_forest"}') == []
    r, _ = _run([
        call("recommend_models", task_type="classification", n_rows=150, n_features=4, n_classes=3),
        answer("AdaBoost n'est pas dans le catalogue E2 ; utilise plutôt Random Forest ou XGBoost."),
    ], text="Puis-je utiliser AdaBoost ?")
    assert r.grounded and not r.fallback_used and r.hallucinated_models == []


def test_out_of_range_and_invalid_enum_hyperparameters_are_caught():
    # Out of range: max_depth=500 (catalog max for random_forest is 64)
    r, llm = _run([
        call("recommend_models", task_type="classification", n_rows=150, n_features=4, n_classes=3),
        answer("Utilise Random Forest avec max_depth=500."),
        answer("Utilise Random Forest avec max_depth=500."),
        answer("Utilise Random Forest avec max_depth=500."),
    ])
    assert r.fallback_used and any("max_depth=500" in p for p in r.hallucinated_params)
    assert "max_depth=500 dépasse la limite du catalogue ([1], [64])" in r.answer
    repairs = [m["content"] for m in llm.requests[-1].messages if "hyperparamètres invalides" in m["content"]]
    assert len(repairs) == 2

    # Invalid enum: kernel="sigmoid" for one_class_svm (allowed: rbf, linear, poly)
    bad = ungrounded_hyperparams(
        'Utilise one_class_svm avec kernel="sigmoid".',
        [],
        '{"model_id": "one_class_svm"}',
    )
    assert any("valeur non autorisée, choix possibles : rbf, linear, poly" in b for b in bad)


def test_explain_adaboost_from_kb_has_no_fallback_while_train_extra_trees_triggers_not_trainable():
    model = "test-kb-adaboost"
    _clear_model(model)
    clients, e1, _, _ = make_clients()
    e1.kb_documents = [{
        "id": 77,
        "title": "Méthodes d'ensemble — Boosting",
        "category": "KNOWLEDGE_BASE_ORIGINALE",
        "source_file": "boosting.md",
        "content": "## AdaBoost\nAdaBoost combine séquentiellement des classifieurs faibles en repondérant les erreurs.",
        "created_at": "2026-12-18T10:00:00+00:00",
    }]
    e1.kb_algorithms = []
    rag = KnowledgeRAG(bow, model=model, min_score=BOW_MIN)
    rag.sync(clients)

    reg = build_registry(rag)
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, knowledge_rag=rag)

    # 1. "Explique AdaBoost" -> grounded by E1 KB chunk, NO fallback
    r_exp = Agent(FakeLLM([
        call("search_knowledge", query="AdaBoost classifieurs faibles", kind="all"),
        answer("Selon la base de connaissances E1, AdaBoost combine séquentiellement des classifieurs faibles en repondérant les erreurs."),
    ]), reg).run("Explique AdaBoost", ctx)
    assert r_exp.grounded and not r_exp.fallback_used and r_exp.hallucinated_models == []
    assert "AdaBoost" in r_exp.answer

    # 2. "Entraîne Extra Trees sur Iris" -> Extra Trees not in E2 catalog -> triggers not-trainable message
    r_train = Agent(FakeLLM([
        call("recommend_models", task_type="classification", n_rows=150, n_features=4, n_classes=3),
        answer("Je vais entraîner Extra Trees sur Iris."),
        answer("Je vais entraîner Extra Trees sur Iris."),
        answer("Je vais entraîner Extra Trees sur Iris."),
    ]), reg).run("Entraîne Extra Trees sur Iris", ctx)
    assert r_train.fallback_used and r_train.hallucinated_models == ["extra_trees"]
    assert "extra_trees n'est pas entraînable dans E2 actuellement" in r_train.answer
    _clear_model(model)


def test_theoretical_model_returned_by_search_knowledge_is_allowed():
    model = "test-kb-naive-bayes"
    _clear_model(model)
    clients, e1, _, _ = make_clients()
    e1.kb_documents = []
    e1.kb_algorithms = [{
        "id": 19, "name": "Naive Bayes", "category": "Machine Learning",
        "description": "Classifieur probabiliste basé sur le théorème de Bayes.",
        "formula": "P(y|x) ∝ P(y) ∏ P(x_i|y)", "assumptions": "Indépendance conditionnelle.",
        "limitations": "Référence théorique uniquement.", "implementation_status": "THEORETICAL_REFERENCE",
        "test_cases": [],
    }]
    rag = KnowledgeRAG(bow, model=model, min_score=BOW_MIN)
    rag.sync(clients)

    reg = build_registry(rag)
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, knowledge_rag=rag)
    script = [
        call("search_knowledge", query="Naive Bayes classifieur probabiliste", kind="algorithms"),
        answer("Selon la base de connaissances E1, Naive Bayes est une référence théorique basée sur le théorème de Bayes."),
    ]
    r = Agent(FakeLLM(script), reg).run("Explique le classifieur probabiliste.", ctx)
    assert r.grounded and not r.fallback_used and r.hallucinated_models == []
    _clear_model(model)


# ------------------------------------------------------------------ Runtime statistical test-name grounding
def test_stat_test_grounded_via_search_knowledge_chunk():
    model = "test-kb-friedman"
    _clear_model(model)
    clients, e1, _, _ = make_clients()
    e1.kb_documents = [{
        "id": 88, "title": "Tests non paramétriques appariés", "category": "E1_REFERENCE_COMPLETE",
        "source_file": "paired.md",
        "content": "## Friedman\nLe test de Friedman compare 3 mesures répétées ou plus sans hypothèse de normalité.",
        "created_at": "2026-12-18T10:00:00+00:00",
    }]
    e1.kb_algorithms = []
    rag = KnowledgeRAG(bow, model=model, min_score=BOW_MIN)
    rag.sync(clients)

    reg = build_registry(rag)
    ctx = ToolContext(project_id=PROJECT, mode="guided", clients=clients, knowledge_rag=rag)
    r = Agent(FakeLLM([
        call("search_knowledge", query="test de Friedman mesures répétées", kind="all"),
        answer("Selon la base de connaissances, le test de Friedman compare 3 mesures répétées ou plus."),
    ]), reg).run("Quel test pour 3 mesures répétées ?", ctx)
    assert r.grounded and not r.fallback_used and r.hallucinated_tests == []
    _clear_model(model)


def test_stat_test_grounded_via_e1_runnable_catalog():
    # Mann-Whitney U is in E1's runnable stat_tests.py catalog -> grounded even without a KB chunk mentioning it
    r, _ = _run([
        answer("Pour comparer deux groupes non normaux, vous pouvez utiliser Mann-Whitney U après Shapiro-Wilk."),
    ], text="Quel test pour deux groupes ?")
    assert r.grounded and not r.fallback_used and r.hallucinated_tests == []


def test_stat_test_ungrounded_repairs_then_falls_back_keeping_grounded_part():
    # Friedman is NOT in E1's runnable catalog and no KB chunk returned it -> 2 repairs, then fallback
    # keeping the grounded sentence (Mann-Whitney U) and flagging Friedman as not in KB.
    bad_ans = "Pour 2 groupes, utilisez Mann-Whitney U. Pour des mesures répétées, utilisez le test de Friedman."
    r, llm = _run([
        answer(bad_ans),
        answer(bad_ans),
        answer(bad_ans),
    ], text="Quels tests non paramétriques ?")
    assert r.fallback_used and r.hallucinated_tests == ["friedman"]
    assert "friedman n'est pas dans ma base de connaissances." in r.answer
    assert "Mann-Whitney U" in r.answer  # grounded sentence preserved
    assert "mesures répétées" not in r.answer  # ungrounded sentence removed
    repairs = [m["content"] for m in llm.requests[-1].messages if "tests statistiques ne figurent" in m["content"]]
    assert len(repairs) == 2


def test_stat_test_negated_mention_is_allowed():
    r, _ = _run([
        answer("Le test de Friedman n'est pas dans ma base de connaissances ; utilisez Kruskal-Wallis pour plusieurs groupes."),
    ], text="Puis-je utiliser Friedman ?")
    assert r.grounded and not r.fallback_used and r.hallucinated_tests == []
