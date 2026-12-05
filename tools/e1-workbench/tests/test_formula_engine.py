"""Pytest tests for formula_engine execution, oracles, and error handling."""
from __future__ import annotations

import math
import pytest

from core.formula_engine import compute_oracle, execute_algorithm


def test_formula_execution_and_oracle():
    inp = {"values": [2, 4, 6, 8]}
    actual_mean = execute_algorithm("Moyenne (Welford)", inp)
    oracle_mean = compute_oracle("Moyenne (Welford)", inp)
    assert math.isclose(actual_mean, 5.0)
    assert math.isclose(actual_mean, oracle_mean)

    actual_var = execute_algorithm("Variance échantillon (Welford)", inp)
    oracle_var = compute_oracle("Variance échantillon (Welford)", inp)
    assert math.isclose(actual_var, oracle_var, rel_tol=1e-12)


def test_not_implemented_algorithm_raises():
    with pytest.raises(NotImplementedError):
        execute_algorithm("Régression linéaire", {"X": [[1]], "y": [1]})


def test_expected_domain_error():
    with pytest.raises(ValueError):
        execute_algorithm("Transformation Box-Cox", {"X_train": [[0.0], [1.0]]})
