"""Pytest tests for numerical and structural result comparison."""
from __future__ import annotations

import math

from core.result_comparator import compare_results


def test_scalar_within_and_outside_tolerance():
    ok = compare_results(5.0000001, 5.0, tolerance_absolute=1e-6, tolerance_relative=1e-9)
    assert ok.status == "PASS"

    fail = compare_results(5.1, 5.0, tolerance_absolute=1e-6, tolerance_relative=1e-6)
    assert fail.status == "FAIL"
    assert math.isclose(fail.absolute_error, 0.1, rel_tol=1e-12)


def test_nan_and_inf_handling():
    assert compare_results(float("nan"), "NaN").status == "PASS"
    assert compare_results(1.0, "NaN").status == "FAIL"
    assert compare_results(float("inf"), "inf").status == "PASS"
    assert compare_results(float("-inf"), "inf").status == "FAIL"


def test_vector_and_matrix_comparison():
    res = compare_results([[1.0, 0.5], [0.0, 1.0]], [[1.0, 0.5], [0.0, 1.0]])
    assert res.status == "PASS"
    assert res.absolute_error == 0.0

    mismatch = compare_results([1.0, 2.0], [1.0, 2.0, 3.0])
    assert mismatch.status == "FAIL"


def test_near_zero_relative_error():
    res = compare_results(1e-10, 0.0, tolerance_absolute=1e-9, tolerance_relative=1e-6)
    assert res.status == "PASS"
    assert res.relative_error is not None and math.isfinite(res.relative_error)
