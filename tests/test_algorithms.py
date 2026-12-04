"""Pytest end-to-end validation of all E1 reference test cases and report generation."""
from __future__ import annotations

from core.database import DatabaseManager
from core.knowledge_loader import initialize_knowledge_base
from core.report_generator import build_validation_summary, render_markdown_report
from core.test_runner import execute_test_suite, run_single_test_case


def test_all_reference_cases_pass(tmp_path):
    db = DatabaseManager(tmp_path / "e1_val.db")
    init = initialize_knowledge_base(db)
    assert init["test_cases_seeded"] >= 50

    suite = execute_test_suite(db)
    assert suite["failed_tests"] == 0
    assert suite["error_tests"] == 0
    assert suite["passed_tests"] == suite["total_tests"]

    summary = build_validation_summary(db, run_id=suite["run_id"])
    assert len(summary["validated_algorithms"]) >= 25
    assert len(summary["theoretical_algorithms"]) >= 10
    md = render_markdown_report(summary)
    assert "Rapport de Validation Technique" in md


def test_skipped_and_not_implemented_status():
    skipped = run_single_test_case(
        {
            "id": 1,
            "algorithm_name": "Moyenne (Welford)",
            "implementation_status": "IMPLEMENTED",
            "enabled": 0,
            "input_data": "{}",
            "expected_result": "0",
            "tolerance_absolute": 1e-9,
            "tolerance_relative": 1e-6,
        }
    )
    assert skipped["status"] == "SKIPPED"

    not_impl = run_single_test_case(
        {
            "id": 2,
            "algorithm_name": "Régression linéaire",
            "implementation_status": "THEORETICAL_REFERENCE",
            "enabled": 1,
            "input_data": "{}",
            "expected_result": "0",
            "tolerance_absolute": 1e-9,
            "tolerance_relative": 1e-6,
        }
    )
    assert not_impl["status"] == "NOT IMPLEMENTED"
