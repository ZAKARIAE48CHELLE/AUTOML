"""Numerical and structural result comparator for E1 mathematical validation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_EPSILON = 1e-12


@dataclass
class ComparisonOutcome:
    """Result of comparing an actual output against an expected reference."""

    status: str  # PASS | FAIL | ERROR
    absolute_error: float | None
    relative_error: float | None
    detail: str


def _is_nan_token(value: Any) -> bool:
    if isinstance(value, str) and value.strip().lower() == "nan":
        return True
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return True
    return False


def _is_inf_token(value: Any) -> tuple[bool, float]:
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("inf", "+inf", "infinity"):
            return True, float("inf")
        if low in ("-inf", "-infinity"):
            return True, float("-inf")
    if isinstance(value, (float, np.floating)) and math.isinf(float(value)):
        return True, float(value)
    return False, 0.0


def _to_number_if_possible(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.number)):
        return float(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "nan":
            return float("nan")
        if low in ("inf", "+inf", "infinity"):
            return float("inf")
        if low in ("-inf", "-infinity"):
            return float("-inf")
    return None


def _compare_scalars(
    actual: float,
    expected: float,
    tol_abs: float,
    tol_rel: float,
    epsilon: float = DEFAULT_EPSILON,
) -> ComparisonOutcome:
    if math.isnan(expected) and math.isnan(actual):
        return ComparisonOutcome("PASS", 0.0, 0.0, "Les deux valeurs sont NaN comme attendu.")
    if math.isnan(expected) or math.isnan(actual):
        return ComparisonOutcome(
            "FAIL", None, None, f"Discordance NaN : obtenu={actual}, attendu={expected}."
        )

    if math.isinf(expected) or math.isinf(actual):
        if actual == expected:
            return ComparisonOutcome("PASS", 0.0, 0.0, f"Les deux valeurs valent {expected}.")
        return ComparisonOutcome(
            "FAIL", float("inf"), float("inf"), f"Discordance infini : obtenu={actual}, attendu={expected}."
        )

    abs_err = abs(actual - expected)
    denom = max(abs(expected), epsilon)
    rel_err = abs_err / denom
    threshold = tol_abs + tol_rel * abs(expected)

    if abs_err <= threshold:
        return ComparisonOutcome(
            "PASS",
            float(abs_err),
            float(rel_err),
            f"Conforme (err_abs={abs_err:.3e} <= seuil={threshold:.3e}).",
        )
    return ComparisonOutcome(
        "FAIL",
        float(abs_err),
        float(rel_err),
        f"Hors tolérance (err_abs={abs_err:.3e} > seuil={threshold:.3e}).",
    )


def _compare_arrays(
    actual_arr: np.ndarray,
    expected_arr: np.ndarray,
    tol_abs: float,
    tol_rel: float,
    epsilon: float = DEFAULT_EPSILON,
) -> ComparisonOutcome:
    if actual_arr.shape != expected_arr.shape:
        return ComparisonOutcome(
            "FAIL",
            None,
            None,
            f"Dimensions incompatibles : obtenu={actual_arr.shape}, attendu={expected_arr.shape}.",
        )

    if actual_arr.dtype == bool or expected_arr.dtype == bool:
        a_bool = actual_arr.astype(bool)
        e_bool = expected_arr.astype(bool)
        if np.array_equal(a_bool, e_bool):
            return ComparisonOutcome("PASS", 0.0, 0.0, "Vecteurs booléens identiques.")
        mismatches = int(np.sum(a_bool != e_bool))
        return ComparisonOutcome(
            "FAIL", float(mismatches), float(mismatches / max(a_bool.size, 1)),
            f"{mismatches} élément(s) booléen(s) différent(s)."
        )

    a_flat = actual_arr.astype(float).ravel()
    e_flat = expected_arr.astype(float).ravel()
    max_abs = 0.0
    max_rel = 0.0
    for idx, (a_val, e_val) in enumerate(zip(a_flat, e_flat)):
        res = _compare_scalars(float(a_val), float(e_val), tol_abs, tol_rel, epsilon)
        if res.status != "PASS":
            return ComparisonOutcome(
                "FAIL",
                res.absolute_error,
                res.relative_error,
                f"Élément [{idx}] : {res.detail}",
            )
        if res.absolute_error is not None:
            max_abs = max(max_abs, res.absolute_error)
        if res.relative_error is not None:
            max_rel = max(max_rel, res.relative_error)

    return ComparisonOutcome(
        "PASS",
        float(max_abs),
        float(max_rel),
        f"Tous les {a_flat.size} éléments conformes (max err_abs={max_abs:.3e}).",
    )


def compare_results(
    actual: Any,
    expected: Any,
    tolerance_absolute: float = 1e-9,
    tolerance_relative: float = 1e-6,
    epsilon: float = DEFAULT_EPSILON,
) -> ComparisonOutcome:
    """Compare actual and expected results supporting scalars, arrays, dicts, NaN, inf, and strings."""
    if _is_nan_token(expected) or _is_nan_token(actual):
        a_num = _to_number_if_possible(actual)
        e_num = _to_number_if_possible(expected)
        if a_num is not None and e_num is not None:
            return _compare_scalars(a_num, e_num, tolerance_absolute, tolerance_relative, epsilon)
        return ComparisonOutcome("FAIL", None, None, f"Discordance NaN : obtenu={actual}, attendu={expected}.")

    is_inf_e, e_inf_val = _is_inf_token(expected)
    is_inf_a, a_inf_val = _is_inf_token(actual)
    if is_inf_e or is_inf_a:
        if is_inf_e and is_inf_a and e_inf_val == a_inf_val:
            return ComparisonOutcome("PASS", 0.0, 0.0, f"Les deux valeurs valent {e_inf_val}.")
        return ComparisonOutcome("FAIL", float("inf"), float("inf"), f"Discordance infini : obtenu={actual}, attendu={expected}.")

    # Dict comparison (recursive)
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return ComparisonOutcome("FAIL", None, None, f"Type attendu dict, obtenu {type(actual).__name__}.")
        max_abs = 0.0
        max_rel = 0.0
        for key, exp_val in expected.items():
            if key not in actual:
                return ComparisonOutcome("FAIL", None, None, f"Clé manquante dans le résultat : '{key}'.")
            sub = compare_results(actual[key], exp_val, tolerance_absolute, tolerance_relative, epsilon)
            if sub.status != "PASS":
                return ComparisonOutcome("FAIL", sub.absolute_error, sub.relative_error, f"Clé '{key}': {sub.detail}")
            if sub.absolute_error is not None:
                max_abs = max(max_abs, sub.absolute_error)
            if sub.relative_error is not None:
                max_rel = max(max_rel, sub.relative_error)
        return ComparisonOutcome("PASS", float(max_abs), float(max_rel), "Structure dictionnaire conforme.")

    # Sequence / ndarray comparison
    if isinstance(expected, (list, tuple, np.ndarray)) or isinstance(actual, (list, tuple, np.ndarray)):
        try:
            a_arr = np.asarray(actual)
            e_arr = np.asarray(expected)
            if a_arr.dtype.kind in ("U", "S", "O") or e_arr.dtype.kind in ("U", "S", "O"):
                # Try numeric conversion first, else exact list equality
                try:
                    a_num = np.asarray(actual, dtype=float)
                    e_num = np.asarray(expected, dtype=float)
                    return _compare_arrays(a_num, e_num, tolerance_absolute, tolerance_relative, epsilon)
                except (TypeError, ValueError):
                    if a_arr.tolist() == e_arr.tolist():
                        return ComparisonOutcome("PASS", 0.0, 0.0, "Séquences non numériques identiques.")
                    return ComparisonOutcome("FAIL", None, None, f"Séquences différentes : {actual} != {expected}.")
            return _compare_arrays(a_arr, e_arr, tolerance_absolute, tolerance_relative, epsilon)
        except Exception as exc:
            return ComparisonOutcome("FAIL", None, None, f"Erreur de comparaison vectorielle : {exc}")

    # Booleans
    if isinstance(expected, (bool, np.bool_)) or isinstance(actual, (bool, np.bool_)):
        if bool(actual) == bool(expected):
            return ComparisonOutcome("PASS", 0.0, 0.0, "Valeur booléenne conforme.")
        return ComparisonOutcome("FAIL", 1.0, 1.0, f"Booléen différent : obtenu={actual}, attendu={expected}.")

    # Numeric scalars
    a_num = _to_number_if_possible(actual)
    e_num = _to_number_if_possible(expected)
    if a_num is not None and e_num is not None:
        return _compare_scalars(a_num, e_num, tolerance_absolute, tolerance_relative, epsilon)

    # Fallback: exact equality for strings/other non-numeric types
    if actual == expected:
        return ComparisonOutcome("PASS", 0.0, 0.0, "Valeur exacte conforme.")
    return ComparisonOutcome("FAIL", None, None, f"Valeur différente : obtenu={actual!r}, attendu={expected!r}.")
