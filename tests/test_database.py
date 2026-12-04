"""Pytest tests for SQLite database schema, CRUD, FTS5 search, and dashboard stats."""
from __future__ import annotations

from core.database import DatabaseManager
from core.knowledge_loader import import_reference_documents, seed_algorithms, seed_reference_cases
from core.test_runner import execute_test_suite


def test_schema_and_crud(tmp_path):
    db = DatabaseManager(tmp_path / "test.db")
    doc_id = db.upsert_document("Doc Test", "CAT", "doc_test.md", "# Title\nWelford variance formula.")
    assert doc_id > 0

    algo_id = db.upsert_algorithm(
        name="Test Algo",
        category="Statistiques",
        description="Calcul de moyenne",
        formula="mu = sum(x)/n",
        implementation_status="IMPLEMENTED",
        python_module="e1.profile",
        python_function="RunningMoments.mean",
        reference_document_id=doc_id,
    )
    assert algo_id > 0

    algos = db.get_algorithms()
    assert len(algos) == 1
    assert algos[0]["reference_title"] == "Doc Test"

    found_docs = db.search_documents("Welford")
    assert len(found_docs) == 1

    found_algos = db.search_algorithms("moyenne")
    assert len(found_algos) == 1


def test_import_and_dashboard_stats(tmp_path):
    db = DatabaseManager(tmp_path / "full.db")
    counts = import_reference_documents(db)
    assert counts["E1_ALGORITHMS_DOCS"] >= 7
    assert counts["E1_REFERENCE_COMPLETE"] >= 10

    algo_count = seed_algorithms(db)
    assert algo_count >= 40

    case_count = seed_reference_cases(db)
    assert case_count >= 50

    summary = execute_test_suite(db)
    assert summary["total_tests"] == case_count
    assert summary["passed_tests"] == case_count

    stats = db.get_dashboard_stats()
    assert stats["total_algorithms"] == algo_count
    assert stats["total_test_cases"] == case_count
    assert stats["pass_rate_pct"] == 100.0
