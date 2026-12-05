"""Automated test runner that executes E1 reference test cases and logs results to SQLite."""
from __future__ import annotations

import json
import time
from typing import Any

from core.database import DatabaseManager
from core.formula_engine import ALGORITHM_REGISTRY, execute_algorithm
from core.result_comparator import compare_results


def _parse_json_field(raw: Any) -> Any:
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def run_single_test_case(
    test_case: dict[str, Any],
    tolerance_override: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Execute one test case dict and return the structured result dict."""
    algo_name = test_case["algorithm_name"]
    impl_status = test_case.get("implementation_status", "IMPLEMENTED")
    enabled = bool(test_case.get("enabled", 1))

    if not enabled:
        return {
            "test_case_id": test_case["id"],
            "actual_result": None,
            "expected_result": test_case["expected_result"],
            "absolute_error": None,
            "relative_error": None,
            "status": "SKIPPED",
            "error_message": "Cas de test désactivé.",
            "execution_time_ms": 0.0,
        }

    if impl_status != "IMPLEMENTED" or algo_name not in ALGORITHM_REGISTRY:
        return {
            "test_case_id": test_case["id"],
            "actual_result": None,
            "expected_result": test_case["expected_result"],
            "absolute_error": None,
            "relative_error": None,
            "status": "NOT IMPLEMENTED",
            "error_message": f"Algorithme '{algo_name}' ({impl_status}) non implémenté dans e1.",
            "execution_time_ms": 0.0,
        }

    input_data = _parse_json_field(test_case["input_data"])
    expected = _parse_json_field(test_case["expected_result"])
    tol_abs, tol_rel = (
        tolerance_override
        if tolerance_override is not None
        else (float(test_case["tolerance_absolute"]), float(test_case["tolerance_relative"]))
    )

    t0 = time.perf_counter()
    # Handle expected error cases
    if isinstance(expected, dict) and "expected_error" in expected:
        expected_exc = expected["expected_error"]
        try:
            actual = execute_algorithm(algo_name, input_data)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "test_case_id": test_case["id"],
                "actual_result": actual,
                "expected_result": expected,
                "absolute_error": None,
                "relative_error": None,
                "status": "FAIL",
                "error_message": f"Exception '{expected_exc}' attendue mais aucune erreur levée.",
                "execution_time_ms": round(elapsed_ms, 3),
            }
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            exc_name = type(exc).__name__
            if exc_name == expected_exc or expected_exc == "Exception":
                return {
                    "test_case_id": test_case["id"],
                    "actual_result": f"{exc_name}: {exc}",
                    "expected_result": expected,
                    "absolute_error": 0.0,
                    "relative_error": 0.0,
                    "status": "PASS",
                    "error_message": None,
                    "execution_time_ms": round(elapsed_ms, 3),
                }
            return {
                "test_case_id": test_case["id"],
                "actual_result": f"{exc_name}: {exc}",
                "expected_result": expected,
                "absolute_error": None,
                "relative_error": None,
                "status": "FAIL",
                "error_message": f"Exception '{expected_exc}' attendue, obtenu '{exc_name}'.",
                "execution_time_ms": round(elapsed_ms, 3),
            }

    # Normal execution
    try:
        actual = execute_algorithm(algo_name, input_data)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "test_case_id": test_case["id"],
            "actual_result": None,
            "expected_result": expected,
            "absolute_error": None,
            "relative_error": None,
            "status": "ERROR",
            "error_message": f"{type(exc).__name__}: {exc}",
            "execution_time_ms": round(elapsed_ms, 3),
        }

    outcome = compare_results(
        actual=actual,
        expected=expected,
        tolerance_absolute=tol_abs,
        tolerance_relative=tol_rel,
    )
    return {
        "test_case_id": test_case["id"],
        "actual_result": actual,
        "expected_result": expected,
        "absolute_error": outcome.absolute_error,
        "relative_error": outcome.relative_error,
        "status": outcome.status,
        "error_message": None if outcome.status == "PASS" else outcome.detail,
        "execution_time_ms": round(elapsed_ms, 3),
    }


def execute_test_suite(
    db: DatabaseManager,
    algorithm_id: int | None = None,
    category: str | None = None,
    only_enabled: bool = True,
) -> dict[str, Any]:
    """Run matching test cases, persist a test_run and test_results, and return summary."""
    cases = db.get_test_cases(algorithm_id=algorithm_id, category=category, only_enabled=only_enabled)
    run_id = db.create_test_run()

    passed = failed = errors = skipped = 0
    results: list[dict[str, Any]] = []

    for case in cases:
        res = run_single_test_case(case)
        status = res["status"]
        if status == "PASS":
            passed += 1
        elif status == "FAIL":
            failed += 1
        elif status == "ERROR":
            errors += 1
        else:
            skipped += 1

        db.insert_test_result(
            test_run_id=run_id,
            test_case_id=res["test_case_id"],
            actual_result=res["actual_result"],
            expected_result=res["expected_result"],
            absolute_error=res["absolute_error"],
            relative_error=res["relative_error"],
            status=status,
            error_message=res["error_message"],
            execution_time_ms=res["execution_time_ms"],
        )
        res["algorithm_name"] = case["algorithm_name"]
        res["test_name"] = case["test_name"]
        res["test_category"] = case["test_category"]
        results.append(res)

    db.complete_test_run(
        run_id=run_id,
        total_tests=len(cases),
        passed_tests=passed,
        failed_tests=failed,
        error_tests=errors,
        skipped_tests=skipped,
        execution_status="COMPLETED",
    )

    return {
        "run_id": run_id,
        "total_tests": len(cases),
        "passed_tests": passed,
        "failed_tests": failed,
        "error_tests": errors,
        "skipped_tests": skipped,
        "results": results,
    }
