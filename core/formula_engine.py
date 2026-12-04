"""Formula execution engine bridging E1 Python implementations and independent oracles."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALGORITHMS_ROOT = PROJECT_ROOT / "AI_Studio_E1_Algorithms"
if str(ALGORITHMS_ROOT) not in sys.path:
    sys.path.insert(0, str(ALGORITHMS_ROOT))

from e1.associations import (  # noqa: E402
    correlation_matrix,
    cramers_v_bergsma,
    eta_squared,
    kendall_tau_b,
    mutual_information,
    pearson,
    spearman,
    vif_from_correlation,
)
from e1.imbalance import class_imbalance_report  # noqa: E402
from e1.leakage import chronological_order_check, duplicate_overlap, group_overlap  # noqa: E402
from e1.optimization import (  # noqa: E402
    amdahl_speedup,
    canonical_pipeline_hash,
    dkw_required_sample_size,
    nested_cv_fit_count,
)
from e1.outliers import (  # noqa: E402
    isolation_forest_flags,
    modified_zscore_flags,
    tukey_flags,
    zscore_flags,
)
from e1.preprocessing import (  # noqa: E402
    additive_target_encoding_crossfit,
    boxcox_transform_fit,
    build_tabular_preprocessor,
    frequency_mapping_fit,
    frequency_mapping_transform,
    yeojohnson_transform_fit,
)
from e1.profile import (  # noqa: E402
    RunningMoments,
    missing_rate,
    profile_dataframe,
    profile_numeric,
    quantile_type7,
    quantile_type8,
)
from e1.quality import completeness_score, uniqueness_score, weighted_harmonic_quality  # noqa: E402
from e1.splitting import (  # noqa: E402
    duplicate_contamination_probability,
    stratified_counts_largest_remainder,
)


def _clean_values(values: list[Any]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


# ---------------------------------------------------------------------------
# Executors (call the real E1 implementations)
# ---------------------------------------------------------------------------

def _exec_welford_mean(inp: dict[str, Any]) -> float:
    rm = RunningMoments().update(inp["values"])
    if "merge_values" in inp:
        rm2 = RunningMoments().update(inp["merge_values"])
        rm.merge(rm2)
    return float(rm.mean) if rm.n > 0 else float("nan")


def _exec_welford_variance(inp: dict[str, Any]) -> float:
    rm = RunningMoments().update(inp["values"])
    if "merge_values" in inp:
        rm2 = RunningMoments().update(inp["merge_values"])
        rm.merge(rm2)
    return float(rm.variance)


def _exec_std_sample(inp: dict[str, Any]) -> float:
    res = profile_numeric(pd.Series(inp["values"]))
    return float(res.get("std_sample", float("nan")))


def _exec_skew_type2(inp: dict[str, Any]) -> float:
    return float(RunningMoments().update(inp["values"]).skew_type2)


def _exec_kurtosis_type2(inp: dict[str, Any]) -> float:
    return float(RunningMoments().update(inp["values"]).kurtosis_excess_type2)


def _exec_quantile_type7(inp: dict[str, Any]) -> float:
    vals = _clean_values(inp["values"])
    return float(quantile_type7(vals, float(inp.get("q", 0.5))))


def _exec_quantile_type8(inp: dict[str, Any]) -> float:
    vals = _clean_values(inp["values"])
    return float(quantile_type8(vals, float(inp.get("q", 0.5))))


def _exec_missing_rate(inp: dict[str, Any]) -> float:
    return float(missing_rate(pd.Series(inp["values"], dtype="object" if not inp["values"] else None)))


def _exec_profile_dataframe(inp: dict[str, Any]) -> dict[str, Any]:
    df = pd.DataFrame(inp["data"])
    prof = profile_dataframe(df)
    return {
        "n_rows": prof["n_rows"],
        "n_columns": prof["n_columns"],
        "duplicate_rows": prof["duplicate_rows"],
    }


def _exec_tukey_flags(inp: dict[str, Any]) -> list[bool]:
    flags, _ = tukey_flags(inp["values"], factor=float(inp.get("factor", 1.5)))
    return flags.tolist()


def _exec_zscore_flags(inp: dict[str, Any]) -> list[bool]:
    flags, _ = zscore_flags(inp["values"], threshold=float(inp.get("threshold", 3.0)))
    return flags.tolist()


def _exec_modified_zscore_flags(inp: dict[str, Any]) -> list[bool]:
    flags, _ = modified_zscore_flags(inp["values"], threshold=float(inp.get("threshold", 3.5)))
    return flags.tolist()


def _exec_isolation_forest(inp: dict[str, Any]) -> list[bool]:
    X = np.asarray(inp["X"], dtype=float)
    flags, _ = isolation_forest_flags(
        X,
        contamination=inp.get("contamination", "auto"),
        random_state=int(inp.get("random_state", 42)),
    )
    return flags.tolist()


def _exec_pearson(inp: dict[str, Any]) -> float:
    return float(pearson(inp["x"], inp["y"]))


def _exec_spearman(inp: dict[str, Any]) -> float:
    return float(spearman(inp["x"], inp["y"]))


def _exec_kendall(inp: dict[str, Any]) -> float:
    return float(kendall_tau_b(inp["x"], inp["y"]))


def _exec_eta_squared(inp: dict[str, Any]) -> float:
    return float(eta_squared(inp["numeric"], inp["categorical"]))


def _exec_cramers_v(inp: dict[str, Any]) -> float:
    return float(cramers_v_bergsma(inp["x"], inp["y"]))


def _exec_mutual_info(inp: dict[str, Any]) -> float:
    return float(
        mutual_information(
            inp["x"],
            inp["y"],
            task=inp.get("task", "regression"),
            random_state=int(inp.get("random_state", 42)),
            n_neighbors=int(inp.get("n_neighbors", 3)),
        )
    )


def _exec_corr_matrix(inp: dict[str, Any]) -> list[list[float]]:
    return correlation_matrix(inp["X"]).tolist()


def _exec_vif(inp: dict[str, Any]) -> list[float]:
    res = vif_from_correlation(inp["X"], condition_threshold=float(inp.get("condition_threshold", 1e12)))
    return [float(v) for v in res["vif"]]


def _exec_scaler_pipeline(scaler_name: str, inp: dict[str, Any]) -> list[list[float]]:
    X_train = pd.DataFrame(inp["X_train"])
    prep = build_tabular_preprocessor(
        numeric_strategy=inp.get("numeric_strategy", "median"),
        scaler=scaler_name,
        categorical_strategy=inp.get("categorical_strategy", "most_frequent"),
    )
    if "X_test" in inp and inp["X_test"] is not None:
        prep.fit(X_train)
        out = prep.transform(pd.DataFrame(inp["X_test"]))
    else:
        out = prep.fit_transform(X_train)
    if hasattr(out, "toarray"):
        out = out.toarray()
    return np.asarray(out, dtype=float).tolist()


def _exec_boxcox(inp: dict[str, Any]) -> list[list[float]]:
    X_train = np.asarray(inp["X_train"], dtype=float)
    if X_train.ndim == 1:
        X_train = X_train.reshape(-1, 1)
    if "X_other" in inp and inp["X_other"] is not None:
        X_other = np.asarray(inp["X_other"], dtype=float)
        if X_other.ndim == 1:
            X_other = X_other.reshape(-1, 1)
        _, out, _ = boxcox_transform_fit(X_train, X_other)
        return np.asarray(out, dtype=float).tolist()
    transformed, _ = boxcox_transform_fit(X_train)
    return np.asarray(transformed, dtype=float).tolist()


def _exec_yeojohnson(inp: dict[str, Any]) -> list[list[float]]:
    X_train = np.asarray(inp["X_train"], dtype=float)
    if X_train.ndim == 1:
        X_train = X_train.reshape(-1, 1)
    if "X_other" in inp and inp["X_other"] is not None:
        X_other = np.asarray(inp["X_other"], dtype=float)
        if X_other.ndim == 1:
            X_other = X_other.reshape(-1, 1)
        _, out, _ = yeojohnson_transform_fit(X_train, X_other)
        return np.asarray(out, dtype=float).tolist()
    transformed, _ = yeojohnson_transform_fit(X_train)
    return np.asarray(transformed, dtype=float).tolist()


def _exec_frequency_encoding(inp: dict[str, Any]) -> list[float]:
    mapping = frequency_mapping_fit(inp["train"])
    target = inp.get("test", inp["train"])
    return frequency_mapping_transform(target, mapping, unknown_value=float(inp.get("unknown_value", 0.0))).tolist()


def _exec_target_encoding(inp: dict[str, Any]) -> list[float]:
    oof, _, _ = additive_target_encoding_crossfit(
        inp["X"],
        inp["y"],
        n_splits=int(inp.get("n_splits", 2)),
        smoothing=float(inp.get("smoothing", 10.0)),
        random_state=int(inp.get("random_state", 42)),
    )
    return oof.tolist()


def _exec_imbalance(inp: dict[str, Any]) -> dict[str, Any]:
    rep = class_imbalance_report(inp["y"])
    return {
        "imbalance_ratio": rep.get("imbalance_ratio", float("nan")),
        "normalized_entropy": rep.get("normalized_entropy", float("nan")),
    }


def _exec_stratified_counts(inp: dict[str, Any]) -> dict[str, Any]:
    return stratified_counts_largest_remainder(inp["y"], inp["ratios"])


def _exec_contamination_prob(inp: dict[str, Any]) -> float:
    return float(
        duplicate_contamination_probability(
            int(inp["k"]),
            float(inp.get("r_train", 0.7)),
            float(inp.get("r_val", 0.15)),
            float(inp.get("r_test", 0.15)),
        )
    )


def _exec_leakage_audit(inp: dict[str, Any]) -> dict[str, Any]:
    mode = inp.get("mode", "duplicate")
    if mode == "group":
        return group_overlap(
            inp["train_groups"],
            validation_groups=inp.get("validation_groups"),
            test_groups=inp.get("test_groups"),
        )
    if mode == "chronological":
        return {"valid": chronological_order_check(inp["train_times"], inp["validation_times"], inp["test_times"])["valid"]}
    return duplicate_overlap(
        pd.DataFrame(inp["train"]),
        validation=pd.DataFrame(inp["validation"]) if inp.get("validation") is not None else None,
        test=pd.DataFrame(inp["test"]) if inp.get("test") is not None else None,
    )


def _exec_harmonic_quality(inp: dict[str, Any]) -> float:
    if inp.get("mode") == "completeness":
        return float(completeness_score(inp["missing_cells"], inp["n_rows"], inp["n_columns"]))
    if inp.get("mode") == "uniqueness":
        return float(uniqueness_score(inp["duplicate_rows"], inp["n_rows"]))
    return float(weighted_harmonic_quality(inp["scores"], inp["weights"]))


def _exec_dkw(inp: dict[str, Any]) -> int:
    return int(dkw_required_sample_size(float(inp.get("epsilon", 0.01)), float(inp.get("delta", 0.05))))


def _exec_nested_cv_amdahl(inp: dict[str, Any]) -> float | int:
    if inp.get("mode") == "amdahl":
        return float(amdahl_speedup(float(inp["serial_fraction"]), int(inp["processors"])))
    return int(nested_cv_fit_count(int(inp["k_outer"]), int(inp["k_inner"]), int(inp["n_configurations"])))


# ---------------------------------------------------------------------------
# Independent Mathematical Oracles (used in Formula Tester & verification)
# ---------------------------------------------------------------------------

def _oracle_mean(inp: dict[str, Any]) -> float:
    vals = list(inp["values"]) + list(inp.get("merge_values", []))
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return sum(clean) / len(clean) if clean else float("nan")


def _oracle_variance(inp: dict[str, Any]) -> float:
    vals = list(inp["values"]) + list(inp.get("merge_values", []))
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n <= 1:
        return float("nan")
    mu = sum(clean) / n
    return sum((x - mu) ** 2 for x in clean) / (n - 1)


def _oracle_std(inp: dict[str, Any]) -> float:
    v = _oracle_variance(inp)
    return math.sqrt(v) if not math.isnan(v) else float("nan")


def _oracle_skew(inp: dict[str, Any]) -> float:
    clean = _clean_values(inp["values"])
    if len(clean) <= 2 or np.std(clean) == 0:
        return float("nan")
    return float(scipy_stats.skew(clean, bias=False))


def _oracle_kurtosis(inp: dict[str, Any]) -> float:
    clean = _clean_values(inp["values"])
    if len(clean) <= 3 or np.std(clean) == 0:
        return float("nan")
    return float(scipy_stats.kurtosis(clean, fisher=True, bias=False))


def _oracle_quantile_t7(inp: dict[str, Any]) -> float:
    clean = sorted(_clean_values(inp["values"]).tolist())
    p = float(inp.get("q", 0.5))
    n = len(clean)
    h = (n - 1) * p
    lo = int(math.floor(h))
    hi = int(math.ceil(h))
    return float(clean[lo] + (h - lo) * (clean[hi] - clean[lo]))


def _oracle_quantile_t8(inp: dict[str, Any]) -> float:
    clean = _clean_values(inp["values"])
    return float(np.quantile(clean, float(inp.get("q", 0.5)), method="median_unbiased"))


def _oracle_missing_rate(inp: dict[str, Any]) -> float:
    vals = inp["values"]
    if not vals:
        return float("nan")
    na_count = sum(1 for v in vals if v is None or (isinstance(v, float) and math.isnan(v)))
    return na_count / len(vals)


def _oracle_pearson(inp: dict[str, Any]) -> float:
    x = [float(v) for v in inp["x"]]
    y = [float(v) for v in inp["y"]]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den > 0 else float("nan")


def _oracle_dkw(inp: dict[str, Any]) -> int:
    eps = float(inp.get("epsilon", 0.01))
    delta = float(inp.get("delta", 0.05))
    return math.ceil(math.log(2.0 / delta) / (2.0 * eps * eps))


def _oracle_harmonic(inp: dict[str, Any]) -> float:
    scores = inp["scores"]
    weights = inp["weights"]
    if any(scores[k] == 0 and weights[k] > 0 for k in scores):
        return 0.0
    total_w = sum(weights.values())
    denom = sum(weights[k] / scores[k] for k in scores if scores[k] > 0)
    return total_w / denom if denom else 0.0


ALGORITHM_REGISTRY: dict[str, dict[str, Any]] = {
    "Moyenne (Welford)": {
        "executor": _exec_welford_mean,
        "oracle": _oracle_mean,
        "default_input": {"values": [2, 4, 6, 8]},
    },
    "Variance échantillon (Welford)": {
        "executor": _exec_welford_variance,
        "oracle": _oracle_variance,
        "default_input": {"values": [2, 4, 6, 8]},
    },
    "Écart-type échantillon": {
        "executor": _exec_std_sample,
        "oracle": _oracle_std,
        "default_input": {"values": [2, 4, 6, 8]},
    },
    "Asymétrie (Skewness Type 2)": {
        "executor": _exec_skew_type2,
        "oracle": _oracle_skew,
        "default_input": {"values": [1, 2, 2, 3, 10]},
    },
    "Kurtosis en excès (Type 2)": {
        "executor": _exec_kurtosis_type2,
        "oracle": _oracle_kurtosis,
        "default_input": {"values": [1, 2, 3, 4, 5, 20]},
    },
    "Quantiles & Médiane (Type 7)": {
        "executor": _exec_quantile_type7,
        "oracle": _oracle_quantile_t7,
        "default_input": {"values": [1, 3, 5, 7, 9], "q": 0.5},
    },
    "Quantiles (Type 8)": {
        "executor": _exec_quantile_type8,
        "oracle": _oracle_quantile_t8,
        "default_input": {"values": [1, 3, 5, 7, 9], "q": 0.25},
    },
    "Taux de valeurs manquantes": {
        "executor": _exec_missing_rate,
        "oracle": _oracle_missing_rate,
        "default_input": {"values": [1.0, None, 3.0, None]},
    },
    "Profilage DataFrame & Distribution": {
        "executor": _exec_profile_dataframe,
        "oracle": None,
        "default_input": {"data": {"a": [1, 2, 2, None], "b": ["x", "y", "y", "z"]}},
    },
    "IQR (Clôtures de Tukey)": {
        "executor": _exec_tukey_flags,
        "oracle": None,
        "default_input": {"values": [10, 12, 11, 13, 12, 100], "factor": 1.5},
    },
    "Z-score": {
        "executor": _exec_zscore_flags,
        "oracle": None,
        "default_input": {"values": [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 100], "threshold": 3.0},
    },
    "Z-score modifié (MAD)": {
        "executor": _exec_modified_zscore_flags,
        "oracle": None,
        "default_input": {"values": [10, 11, 12, 11, 10, 100], "threshold": 3.5},
    },
    "Isolation Forest": {
        "executor": _exec_isolation_forest,
        "oracle": None,
        "default_input": {"X": [[0, 0], [0.1, -0.1], [-0.1, 0.1], [0.05, 0.05], [10, 10]], "contamination": 0.2, "random_state": 42},
    },
    "Corrélation de Pearson": {
        "executor": _exec_pearson,
        "oracle": _oracle_pearson,
        "default_input": {"x": [1, 2, 3, 4], "y": [2, 4, 6, 8]},
    },
    "Corrélation de Spearman": {
        "executor": _exec_spearman,
        "oracle": None,
        "default_input": {"x": [1, 2, 3, 4, 5], "y": [1, 8, 27, 64, 125]},
    },
    "Kendall Tau-b": {
        "executor": _exec_kendall,
        "oracle": None,
        "default_input": {"x": [1, 2, 3, 4], "y": [1, 2, 4, 3]},
    },
    "Eta-squared (Rapport de corrélation)": {
        "executor": _exec_eta_squared,
        "oracle": None,
        "default_input": {"numeric": [10, 10, 20, 20], "categorical": ["A", "A", "B", "B"]},
    },
    "V de Cramér corrigé (Bergsma)": {
        "executor": _exec_cramers_v,
        "oracle": None,
        "default_input": {"x": ["A", "A", "B", "B", "C", "C"], "y": ["X", "X", "Y", "Y", "Z", "Z"]},
    },
    "Information Mutuelle (KSG / sklearn)": {
        "executor": _exec_mutual_info,
        "oracle": None,
        "default_input": {"x": [0, 1, 2, 3, 4, 5, 6, 7], "y": [0, 1, 4, 9, 16, 25, 36, 49], "task": "regression", "random_state": 42},
    },
    "Matrice de corrélation": {
        "executor": _exec_corr_matrix,
        "oracle": None,
        "default_input": {"X": [[1, 2], [2, 4], [3, 6], [4, 8]]},
    },
    "VIF (Variance Inflation Factor)": {
        "executor": _exec_vif,
        "oracle": None,
        "default_input": {"X": [[1, 0], [0, 1], [-1, 0], [0, -1]]},
    },
    "StandardScaler (Pipeline E1)": {
        "executor": lambda inp: _exec_scaler_pipeline("standard", inp),
        "oracle": None,
        "default_input": {"X_train": {"a": [1.0, 2.0, 3.0]}},
    },
    "MinMaxScaler (Pipeline E1)": {
        "executor": lambda inp: _exec_scaler_pipeline("minmax", inp),
        "oracle": None,
        "default_input": {"X_train": {"a": [10.0, 20.0, 30.0]}},
    },
    "RobustScaler (Pipeline E1)": {
        "executor": lambda inp: _exec_scaler_pipeline("robust", inp),
        "oracle": None,
        "default_input": {"X_train": {"a": [1.0, 2.0, 3.0, 4.0, 100.0]}},
    },
    "Transformation Box-Cox": {
        "executor": _exec_boxcox,
        "oracle": None,
        "default_input": {"X_train": [[1.0], [2.0], [4.0], [8.0]]},
    },
    "Transformation Yeo-Johnson": {
        "executor": _exec_yeojohnson,
        "oracle": None,
        "default_input": {"X_train": [[-2.0], [0.0], [2.0], [4.0]]},
    },
    "Encodage fréquentiel": {
        "executor": _exec_frequency_encoding,
        "oracle": None,
        "default_input": {"train": ["A", "A", "B", "C"], "test": ["A", "Z"]},
    },
    "Target Encoding lissé (Cross-fit OOF)": {
        "executor": _exec_target_encoding,
        "oracle": None,
        "default_input": {"X": ["A", "A", "B", "B", "A", "B"], "y": [1, 1, 0, 0, 1, 0], "n_splits": 2, "smoothing": 10.0},
    },
    "Ratio de déséquilibre & Entropie normalisée": {
        "executor": _exec_imbalance,
        "oracle": None,
        "default_input": {"y": [0, 0, 0, 1]},
    },
    "Allocation stratifiée (Plus grands restes)": {
        "executor": _exec_stratified_counts,
        "oracle": None,
        "default_input": {"y": [0]*7 + [1]*3, "ratios": {"train": 0.7, "validation": 0.15}},
    },
    "Probabilité de contamination par doublons": {
        "executor": _exec_contamination_prob,
        "oracle": None,
        "default_input": {"k": 2, "r_train": 0.7, "r_val": 0.15, "r_test": 0.15},
    },
    "Audit de fuite (Leakage)": {
        "executor": _exec_leakage_audit,
        "oracle": None,
        "default_input": {"mode": "duplicate", "train": {"id": [1, 2]}, "test": {"id": [2, 3]}},
    },
    "Score de qualité harmonique pondéré": {
        "executor": _exec_harmonic_quality,
        "oracle": _oracle_harmonic,
        "default_input": {"scores": {"completeness": 0.9, "uniqueness": 0.9}, "weights": {"completeness": 1.0, "uniqueness": 1.0}},
    },
    "Borne DKW (Taille d'échantillon)": {
        "executor": _exec_dkw,
        "oracle": _oracle_dkw,
        "default_input": {"epsilon": 0.01, "delta": 0.05},
    },
    "Budget Validation Imbriquée & Loi d'Amdahl": {
        "executor": _exec_nested_cv_amdahl,
        "oracle": None,
        "default_input": {"k_outer": 5, "k_inner": 3, "n_configurations": 10},
    },
}


def execute_algorithm(algorithm_name: str, input_data: dict[str, Any]) -> Any:
    """Execute an implemented E1 algorithm by name."""
    entry = ALGORITHM_REGISTRY.get(algorithm_name)
    if entry is None:
        raise NotImplementedError(f"Algorithme '{algorithm_name}' non implémenté dans E1.")
    executor: Callable[[dict[str, Any]], Any] = entry["executor"]
    return executor(input_data)


def compute_oracle(algorithm_name: str, input_data: dict[str, Any]) -> Any | None:
    """Compute an independent oracle result if available for the algorithm."""
    entry = ALGORITHM_REGISTRY.get(algorithm_name)
    if entry is None or entry.get("oracle") is None:
        return None
    return entry["oracle"](input_data)
