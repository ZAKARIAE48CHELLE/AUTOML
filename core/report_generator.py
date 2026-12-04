"""Technical validation report generator for E1."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import sklearn

from core.database import DatabaseManager, utc_now_iso
from core.formula_engine import canonical_pipeline_hash


def build_validation_summary(db: DatabaseManager, run_id: int | None = None) -> dict[str, Any]:
    """Assemble structured validation metrics and per-algorithm status from SQLite."""
    algorithms = db.get_algorithms()
    latest_run = (
        next((r for r in db.get_test_runs(limit=100) if r["id"] == run_id), None)
        if run_id is not None
        else db.get_latest_test_run()
    )
    results = db.get_test_results(test_run_id=latest_run["id"]) if latest_run else []

    by_algo: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        by_algo.setdefault(row["algorithm_name"], []).append(row)

    validated_algos: list[dict[str, Any]] = []
    partial_algos: list[dict[str, Any]] = []
    non_conforming_algos: list[dict[str, Any]] = []
    theoretical_algos: list[dict[str, Any]] = []

    for algo in algorithms:
        name = algo["name"]
        if algo["implementation_status"] != "IMPLEMENTED":
            theoretical_algos.append(algo)
            continue
        algo_res = by_algo.get(name, [])
        if not algo_res:
            partial_algos.append({**algo, "pass": 0, "fail": 0, "error": 0, "total": 0})
            continue
        p = sum(1 for r in algo_res if r["status"] == "PASS")
        f = sum(1 for r in algo_res if r["status"] == "FAIL")
        e = sum(1 for r in algo_res if r["status"] == "ERROR")
        entry = {**algo, "pass": p, "fail": f, "error": e, "total": len(algo_res)}
        if f == 0 and e == 0 and p > 0:
            validated_algos.append(entry)
        elif p > 0:
            partial_algos.append(entry)
        else:
            non_conforming_algos.append(entry)

    numerical_failures = [r for r in results if r["status"] == "FAIL"]
    execution_errors = [r for r in results if r["status"] == "ERROR"]

    recommendations: list[str] = []
    if numerical_failures:
        recommendations.append(
            f"Vérifier les {len(numerical_failures)} cas en échec numérique (conventions ddof, tolérances ou gestion NaN)."
        )
    if execution_errors:
        recommendations.append(
            f"Corriger les {len(execution_errors)} erreurs d'exécution détectées lors des cas limites."
        )
    if theoretical_algos:
        recommendations.append(
            f"{len(theoretical_algos)} algorithmes sont documentés comme références théoriques (E2 / Little MCAR) et non implémentés dans e1."
        )
    if not numerical_failures and not execution_errors and validated_algos:
        recommendations.append(
            "Tous les algorithmes E1 implémentés et testés sont conformes aux oracles mathématiques."
        )

    return {
        "generated_at": utc_now_iso(),
        "run": latest_run,
        "validated_algorithms": validated_algos,
        "partial_algorithms": partial_algos,
        "non_conforming_algorithms": non_conforming_algos,
        "theoretical_algorithms": theoretical_algos,
        "numerical_failures": numerical_failures,
        "execution_errors": execution_errors,
        "recommendations": recommendations,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render a technical Markdown validation report from summary data."""
    run = summary.get("run")
    lines = [
        "# Rapport de Validation Technique — AI Studio E1",
        f"**Généré le :** {summary['generated_at']}",
        "",
    ]
    if run:
        executed = run["passed_tests"] + run["failed_tests"] + run["error_tests"]
        rate = (100.0 * run["passed_tests"] / executed) if executed else 0.0
        lines.extend(
            [
                f"## Exécution #{run['id']}",
                f"- **Statut :** {run['execution_status']}",
                f"- **Total tests :** {run['total_tests']}",
                f"- **PASS :** {run['passed_tests']} | **FAIL :** {run['failed_tests']} | **ERROR :** {run['error_tests']} | **SKIPPED :** {run['skipped_tests']}",
                f"- **Taux de conformité :** {rate:.2f} %",
                "",
            ]
        )
    else:
        lines.append("_Aucune exécution enregistrée._\n")

    lines.append(f"## Algorithmes validés ({len(summary['validated_algorithms'])})")
    for a in summary["validated_algorithms"]:
        lines.append(f"- **{a['name']}** ({a['category']}) — {a['pass']}/{a['total']} PASS")

    if summary["partial_algorithms"]:
        lines.append(f"\n## Algorithmes partiellement validés / non testés ({len(summary['partial_algorithms'])})")
        for a in summary["partial_algorithms"]:
            lines.append(f"- **{a['name']}** ({a['category']}) — {a['pass']}/{a['total']} PASS, {a['fail']} FAIL, {a['error']} ERROR")

    if summary["non_conforming_algorithms"]:
        lines.append(f"\n## Algorithmes non conformes ({len(summary['non_conforming_algorithms'])})")
        for a in summary["non_conforming_algorithms"]:
            lines.append(f"- **{a['name']}** ({a['category']}) — {a['fail']} FAIL, {a['error']} ERROR")

    lines.append(f"\n## Références théoriques / Extensions non implémentées dans E1 ({len(summary['theoretical_algorithms'])})")
    for a in summary["theoretical_algorithms"]:
        lines.append(f"- **{a['name']}** ({a['category']}) — `{a['implementation_status']}`")

    if summary["numerical_failures"]:
        lines.append("\n## Échecs numériques")
        for f in summary["numerical_failures"]:
            lines.append(f"- `{f['algorithm_name']} / {f['test_name']}` : {f['error_message']}")

    if summary["execution_errors"]:
        lines.append("\n## Erreurs d'exécution")
        for e in summary["execution_errors"]:
            lines.append(f"- `{e['algorithm_name']} / {e['test_name']}` : {e['error_message']}")

    lines.append("\n## Recommandations")
    for rec in summary["recommendations"]:
        lines.append(f"- {rec}")

    return "\n".join(lines)


def detect_e1_task_type(df: pd.DataFrame, target_col: str | None) -> str:
    """Apply E1 heuristic to infer ML task type from target column."""
    if not target_col or target_col not in df.columns:
        return "clustering"
    s = df[target_col].dropna()
    if s.empty:
        return "unknown"
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        return "binary_classification" if s.nunique() == 2 else "multiclass_classification"
    is_int_like = pd.api.types.is_integer_dtype(s) or bool(np.all(np.mod(s.to_numpy(dtype=float), 1) == 0))
    n_uniq = int(s.nunique())
    if is_int_like and n_uniq <= 20:
        return "binary_classification" if n_uniq == 2 else "multiclass_classification"
    return "regression"


def build_e1_to_e2_handoff(
    dataset_name: str,
    df: pd.DataFrame,
    target_col: str | None,
    profile: dict[str, Any],
    quality_summary: dict[str, Any],
    anomaly_summary: dict[str, Any],
    imbalance_summary: dict[str, Any] | None,
    preprocessing_summary: dict[str, Any],
    validation_checks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a structured E1 -> E2 JSON handoff payload for the LLM."""
    task = detect_e1_task_type(df, target_col)

    # Recommend E2 candidate models based on E1 diagnostics (from 01_CATALOGUE_MODELES.md)
    high_vif = bool(anomaly_summary.get("vif_warning"))
    has_outliers = any(v.get("tukey_outliers", 0) > 0 for v in anomaly_summary.get("columns", {}).values())
    is_imbalanced = bool(imbalance_summary and imbalance_summary.get("imbalance_ratio", 1.0) >= 3.0)

    if task == "regression":
        recommended_models = [
            "Régression Ridge" if high_vif else "Régression linéaire",
            "Régression Lasso",
            "Random Forest",
        ]
    elif task in ("binary_classification", "multiclass_classification"):
        recommended_models = ["Régression logistique", "Random Forest", "Arbres de décision", "SVM"]
    else:
        recommended_models = ["K-Means", "PCA", "Isolation Forest"]

    pipeline_hash = canonical_pipeline_hash(
        steps=["SimpleImputer", preprocessing_summary.get("scaler", "standard"), "OneHotEncoder"],
        parameters={
            "numeric_strategy": preprocessing_summary.get("numeric_strategy", "median"),
            "scaler": preprocessing_summary.get("scaler", "standard"),
            "train_fraction": preprocessing_summary.get("train_fraction", 0.7),
            "target_col": target_col,
        },
        seed=42,
        library_versions={"pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
    )

    return {
        "schema_version": "e1_to_e2_handoff_v1",
        "generated_at": utc_now_iso(),
        "dataset_name": dataset_name,
        "detected_task": task,
        "target_column": target_col,
        "dataset_profile": {
            "n_rows": profile["n_rows"],
            "n_columns": profile["n_columns"],
            "duplicate_rows": profile["duplicate_rows"],
            "numeric_columns": df.select_dtypes(include=["number"]).columns.tolist(),
            "categorical_columns": df.select_dtypes(exclude=["number"]).columns.tolist(),
        },
        "quality_summary": quality_summary,
        "anomalies_and_multicollinearity": anomaly_summary,
        "class_imbalance": imbalance_summary,
        "preprocessing_and_anti_leakage": {
            **preprocessing_summary,
            "has_outliers_detected": has_outliers,
            "is_imbalanced_target": is_imbalanced,
            "high_multicollinearity_vif": high_vif,
        },
        "recommended_e2_models": recommended_models,
        "reproducibility": {
            "random_state": 42,
            "canonical_pipeline_hash": pipeline_hash,
        },
        "validation_checks": validation_checks,
    }
