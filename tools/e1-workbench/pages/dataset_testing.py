"""Page 5 — Dataset Testing: automatic E1 workflow on CSV upload + E1->E2 LLM handoff."""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from core.database import DatabaseManager
from core.formula_engine import (
    build_tabular_preprocessor,
    class_imbalance_report,
    completeness_score,
    correlation_matrix,
    duplicate_overlap,
    isolation_forest_flags,
    modified_zscore_flags,
    pearson,
    profile_dataframe,
    spearman,
    tukey_flags,
    uniqueness_score,
    vif_from_correlation,
    weighted_harmonic_quality,
    yeojohnson_transform_fit,
    zscore_flags,
)
from core.report_generator import build_e1_to_e2_handoff


def _read_uploaded_csv(uploaded: Any, sep_choice: str) -> pd.DataFrame:
    if sep_choice == "Auto":
        return pd.read_csv(uploaded, sep=None, engine="python")
    return pd.read_csv(uploaded, sep=sep_choice)


def _execute_full_dataset_workflow(
    dataset_name: str,
    df: pd.DataFrame,
    target_col: str | None,
    numeric_strategy: str,
    scaler: str,
    train_frac: float,
) -> dict[str, Any]:
    """Run the full E1 workflow on a dataset and return checks + E1->E2 LLM handoff."""
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=["number"]).columns.tolist()
    checks: list[dict[str, Any]] = []

    def _record(name: str, status: str, detail: str, t0: float) -> None:
        checks.append(
            {
                "Algorithme / Test E1": name,
                "Statut": status,
                "Détail": detail,
                "Temps (ms)": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )

    # 1. Profilage
    t0 = time.perf_counter()
    prof = profile_dataframe(df)
    ok_prof = prof["n_rows"] == len(df) and prof["n_columns"] == df.shape[1]
    _record(
        "Profilage DataFrame (profile_dataframe)",
        "PASS" if ok_prof else "FAIL",
        f"{prof['n_rows']} lignes, {prof['n_columns']} colonnes, {prof['duplicate_rows']} doublons.",
        t0,
    )

    # 2. Score de qualité harmonique
    t0 = time.perf_counter()
    missing_cells = int(df.isna().sum().sum())
    c_score = completeness_score(missing_cells, len(df), df.shape[1])
    u_score = uniqueness_score(int(df.duplicated().sum()), len(df))
    q_score = weighted_harmonic_quality(
        {"completeness": c_score, "uniqueness": u_score},
        {"completeness": 1.0, "uniqueness": 1.0},
    )
    quality_summary = {
        "completeness_score": round(c_score, 4),
        "uniqueness_score": round(u_score, 4),
        "weighted_harmonic_quality": round(q_score, 4),
        "missing_cells": missing_cells,
    }
    _record(
        "Score de qualité harmonique (weighted_harmonic_quality)",
        "PASS" if 0.0 <= q_score <= 1.0 else "FAIL",
        f"Complétude={c_score:.3f}, Unicité={u_score:.3f}, Score Q={q_score:.3f}",
        t0,
    )

    # 3. Détection d'anomalies
    anomaly_cols: dict[str, Any] = {}
    if num_cols:
        for col in num_cols:
            arr = df[col].to_numpy(dtype=float)
            t_f, _ = tukey_flags(arr)
            z_f, _ = zscore_flags(arr)
            m_f, _ = modified_zscore_flags(arr)
            anomaly_cols[col] = {
                "tukey_outliers": int(np.sum(t_f)),
                "zscore_outliers": int(np.sum(z_f)),
                "modified_zscore_outliers": int(np.sum(m_f)),
            }

        first_col = num_cols[0]
        _record("Tukey IQR (tukey_flags)", "PASS", f"{anomaly_cols[first_col]['tukey_outliers']} anomalie(s) sur '{first_col}'.", t0)
        _record("Z-score (zscore_flags)", "PASS", f"{anomaly_cols[first_col]['zscore_outliers']} anomalie(s) sur '{first_col}'.", t0)
        _record("Z-score modifié MAD (modified_zscore_flags)", "PASS", f"{anomaly_cols[first_col]['modified_zscore_outliers']} anomalie(s) sur '{first_col}'.", t0)

        t0 = time.perf_counter()
        clean_num = df[num_cols].dropna()
        if len(clean_num) >= 2:
            if_flags, _ = isolation_forest_flags(clean_num.to_numpy(dtype=float), random_state=42)
            _record(
                "Isolation Forest (isolation_forest_flags)",
                "PASS",
                f"{int(np.sum(if_flags))} anomalie(s) multivariée(s) sur {len(clean_num)} lignes complètes.",
                t0,
            )
        else:
            _record("Isolation Forest (isolation_forest_flags)", "SKIPPED", "Moins de 2 lignes numériques complètes.", t0)

    # 4. Corrélations & VIF
    vif_warning = None
    vif_values: dict[str, float] = {}
    corr_mat: list[list[float]] | None = None
    if len(num_cols) >= 2:
        clean_num = df[num_cols].dropna()
        t0 = time.perf_counter()
        if len(clean_num) >= 2:
            r_p = pearson(clean_num[num_cols[0]], clean_num[num_cols[1]])
            r_s = spearman(clean_num[num_cols[0]], clean_num[num_cols[1]])
            R = correlation_matrix(clean_num.to_numpy(dtype=float))
            corr_mat = R.tolist()
            vif = vif_from_correlation(clean_num.to_numpy(dtype=float))
            vif_values = dict(zip(num_cols, vif["vif"]))
            vif_warning = vif.get("warning")
            warn_txt = f" | Alerte: {vif_warning}" if vif_warning else ""
            _record(
                "Corrélations & VIF (pearson, spearman, vif_from_correlation)",
                "PASS" if R.shape == (len(num_cols), len(num_cols)) else "FAIL",
                f"Pearson={r_p:.3f}, Spearman={r_s:.3f} ({num_cols[0]} vs {num_cols[1]}){warn_txt}",
                t0,
            )
        else:
            _record("Corrélations & VIF", "SKIPPED", "Moins de 2 lignes complètes sans NaN.", t0)

    anomaly_summary = {
        "columns": anomaly_cols,
        "vif": vif_values,
        "vif_warning": vif_warning,
    }

    # 5. Déséquilibre de classes
    imbalance_summary = None
    if target_col and target_col in df.columns:
        t0 = time.perf_counter()
        n_uniq = df[target_col].nunique(dropna=True)
        if target_col in cat_cols or n_uniq <= 20:
            imbalance_summary = class_imbalance_report(df[target_col])
            _record(
                "Déséquilibre de classes (class_imbalance_report)",
                "PASS",
                f"K={imbalance_summary['n_classes']}, IR={imbalance_summary['imbalance_ratio']:.2f}, Entropie={imbalance_summary['normalized_entropy']:.3f}",
                t0,
            )
        else:
            _record(
                "Déséquilibre de classes (class_imbalance_report)",
                "SKIPPED",
                f"Cible '{target_col}' continue ({n_uniq} valeurs uniques).",
                t0,
            )

    # 6. Yeo-Johnson
    if num_cols:
        t0 = time.perf_counter()
        clean_num = df[num_cols].dropna()
        if len(clean_num) >= 2:
            yj_out, _ = yeojohnson_transform_fit(clean_num.to_numpy(dtype=float))
            ok_yj = yj_out.shape == clean_num.shape and not np.isnan(yj_out).any()
            _record("Transformation Yeo-Johnson (yeojohnson_transform_fit)", "PASS" if ok_yj else "FAIL", f"Shape={yj_out.shape}", t0)
        else:
            _record("Transformation Yeo-Johnson", "SKIPPED", "Moins de 2 lignes complètes.", t0)

    # 7. Split + Audit Leakage + Prétraitement Pipeline E1
    t0 = time.perf_counter()
    preprocessing_summary: dict[str, Any] = {
        "numeric_strategy": numeric_strategy,
        "scaler": scaler,
        "train_fraction": train_frac,
    }
    X_train_preview = None
    if len(df) >= 4:
        feature_df = df.drop(columns=[target_col]) if (target_col and target_col in df.columns and df.shape[1] > 1) else df
        shuffled = feature_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        split_idx = max(1, min(len(shuffled) - 1, int(round(train_frac * len(shuffled)))))
        train_df = shuffled.iloc[:split_idx].copy()
        test_df = shuffled.iloc[split_idx:].copy()

        leak = duplicate_overlap(train_df, test=test_df)
        prep = build_tabular_preprocessor(numeric_strategy=numeric_strategy, scaler=scaler)
        X_tr = prep.fit_transform(train_df)
        X_te = prep.transform(test_df)
        if hasattr(X_tr, "toarray"):
            X_tr = X_tr.toarray()
            X_te = X_te.toarray()

        no_nan = not np.isnan(X_tr).any() and not np.isnan(X_te).any()
        X_train_preview = X_tr[:5]
        preprocessing_summary.update(
            {
                "train_shape": list(X_tr.shape),
                "test_shape": list(X_te.shape),
                "duplicate_overlap_count": leak["test"]["overlap_count"],
                "no_nan_after_transform": no_nan,
            }
        )
        _record(
            f"Pipeline Prétraitement ({scaler} + {numeric_strategy}) & Leakage",
            "PASS" if no_nan else "FAIL",
            f"Train={X_tr.shape}, Test={X_te.shape}, Doublons inter-splits={leak['test']['overlap_count']}",
            t0,
        )
    else:
        _record("Pipeline Prétraitement & Leakage", "SKIPPED", "Au moins 4 lignes requises pour le split.", t0)

    handoff = build_e1_to_e2_handoff(
        dataset_name=dataset_name,
        df=df,
        target_col=target_col,
        profile=prof,
        quality_summary=quality_summary,
        anomaly_summary=anomaly_summary,
        imbalance_summary=imbalance_summary,
        preprocessing_summary=preprocessing_summary,
        validation_checks=checks,
    )

    return {
        "profile": prof,
        "checks": checks,
        "handoff": handoff,
        "corr_mat": corr_mat,
        "num_cols": num_cols,
        "X_train_preview": X_train_preview,
    }


def render() -> None:
    db: DatabaseManager = st.session_state["db"]
    st.title("📂 Dataset Testing — Workflow Automatique E1 → E2")
    st.markdown(
        "Importez un fichier CSV : le workflow E1 s'exécute automatiquement et génère la **sortie structurée pour le LLM (Handoff E1 → E2)**."
    )

    c_up, c_sep = st.columns([3, 1])
    uploaded = c_up.file_uploader("Importer un fichier CSV", type=["csv"])
    sep_choice = c_sep.selectbox("Séparateur CSV", ["Auto", ",", ";", "\\t"])
    sep_val = "\t" if sep_choice == "\\t" else sep_choice

    use_demo = st.checkbox("Ou utiliser un jeu de données synthétique de démonstration", value=uploaded is None)

    if uploaded is not None:
        try:
            uploaded.seek(0)
            df = _read_uploaded_csv(uploaded, sep_val)
            dataset_name = uploaded.name
        except Exception as exc:
            st.error(f"Erreur de lecture CSV : {exc}")
            return
    elif use_demo:
        dataset_name = "demo_synthetic.csv"
        df = pd.DataFrame(
            {
                "age": [25, 32, np.nan, 45, 29, 38, 41, 120, 35, 28],
                "income": [30000, 42000, 38000, 55000, 33000, np.nan, 51000, 250000, 44000, 36000],
                "segment": ["A", "B", "A", "C", "B", "A", None, "C", "B", "A"],
            }
        )
    else:
        return

    if df.empty:
        st.warning("Le fichier CSV importé est vide.")
        return

    p1, p2, p3, p4 = st.columns(4)
    target_options = ["(Aucune)"] + list(df.columns)
    default_target_idx = 0
    for idx, col in enumerate(df.columns, start=1):
        if col.lower() in ("target", "y", "label", "class"):
            default_target_idx = idx
            break
    target_choice = p1.selectbox("Colonne cible (optionnel)", target_options, index=default_target_idx)
    target_col = None if target_choice == "(Aucune)" else target_choice
    num_strat = p2.selectbox("Imputation numérique", ["median", "mean"])
    scaler = p3.selectbox("Scaler E1", ["standard", "robust", "minmax", "none"])
    train_frac = p4.slider("Fraction Train", 0.5, 0.9, 0.7, 0.05)

    # Exécution automatique du workflow E1 dès l'import du dataset
    wf = _execute_full_dataset_workflow(
        dataset_name=dataset_name,
        df=df,
        target_col=target_col,
        numeric_strategy=num_strat,
        scaler=scaler,
        train_frac=train_frac,
    )
    handoff = wf["handoff"]
    checks_df = pd.DataFrame(wf["checks"])
    n_pass = int((checks_df["Statut"] == "PASS").sum())
    n_fail = int((checks_df["Statut"] == "FAIL").sum())
    n_err = int((checks_df["Statut"] == "ERROR").sum())

    # Sauvegarde automatique dans SQLite (une fois par signature)
    sig = f"{dataset_name}|{len(df)}|{df.shape[1]}|{target_col}|{num_strat}|{scaler}|{train_frac}"
    if st.session_state.get("last_saved_dataset_sig") != sig:
        db.save_dataset_validation(
            dataset_name=dataset_name,
            n_rows=len(df),
            n_columns=df.shape[1],
            detected_task=handoff["detected_task"],
            quality_score=handoff["quality_summary"]["weighted_harmonic_quality"],
            passed_checks=n_pass,
            total_checks=len(checks_df),
            handoff_payload=handoff,
        )
        st.session_state["last_saved_dataset_sig"] = sig

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tâche détectée (E1)", handoff["detected_task"])
    m2.metric("Qualité harmonique (Q)", f"{handoff['quality_summary']['weighted_harmonic_quality']:.3f}")
    m3.metric("Tests E1 réussis", f"{n_pass} / {len(checks_df)}")
    m4.metric("Modèles E2 recommandés", ", ".join(handoff["recommended_e2_models"][:2]))

    tab_handoff, tab_prof, tab_anom, tab_prep = st.tabs(
        [
            "1. Résultats Workflow & Handoff LLM (E2)",
            "2. Aperçu & Profilage",
            "3. Anomalies & Corrélations",
            "4. Prétraitement Anti-Leakage",
        ]
    )

    with tab_handoff:
        if n_fail == 0 and n_err == 0:
            st.success(f"Workflow E1 terminé pour `{dataset_name}` : {n_pass}/{len(checks_df)} contrôles PASS (enregistré dans SQLite).")
        else:
            st.error(f"Anomalies détectées : {n_pass} PASS, {n_fail} FAIL, {n_err} ERROR.")
        st.dataframe(checks_df, use_container_width=True)

        st.subheader("🤖 Sortie structurée pour le LLM (Handoff E1 → E2)")
        st.caption(
            f"Empreinte de reproductibilité (`canonical_pipeline_hash`) : `{handoff['reproducibility']['canonical_pipeline_hash'][:16]}...`"
        )
        handoff_json_str = json.dumps(handoff, indent=2, ensure_ascii=False, default=str)
        st.download_button(
            "⬇️ Télécharger le JSON E1 → E2 pour le LLM / E2",
            data=handoff_json_str.encode("utf-8"),
            file_name=f"e1_to_e2_handoff_{dataset_name.rsplit('.', 1)[0]}.json",
            mime="application/json",
            type="primary",
        )
        st.json(handoff)

    with tab_prof:
        st.dataframe(df.head(20), use_container_width=True)
        col_summary = []
        for col_name, info in wf["profile"]["columns"].items():
            col_summary.append(
                {
                    "Colonne": col_name,
                    "Type": info["dtype"],
                    "Manquants": info["missing_count"],
                    "Taux manquants (%)": round(100.0 * info["missing_rate"], 2),
                    "Uniques": info["n_unique"],
                    "Moyenne": round(info["mean"], 4) if "mean" in info and np.isfinite(info["mean"]) else None,
                    "Écart-type": round(info["std_sample"], 4)
                    if "std_sample" in info and np.isfinite(info["std_sample"])
                    else None,
                }
            )
        st.dataframe(pd.DataFrame(col_summary), use_container_width=True)

    with tab_anom:
        num_cols = wf["num_cols"]
        if num_cols:
            sel_num = st.selectbox("Colonne numérique à inspecter", num_cols)
            t_flags, t_stats = tukey_flags(df[sel_num].to_numpy(dtype=float))
            m_flags, m_stats = modified_zscore_flags(df[sel_num].to_numpy(dtype=float))
            c1, c2 = st.columns(2)
            c1.metric("Outliers Tukey (IQR)", int(np.sum(t_flags)))
            c1.caption(f"Bornes : [{t_stats.get('lower_bound', 'N/A')}, {t_stats.get('upper_bound', 'N/A')}]")
            c2.metric("Outliers Z-score modifié", int(np.sum(m_flags)))
            c2.caption(f"Médiane={m_stats.get('median')}, MAD={m_stats.get('mad')}")

            if wf["corr_mat"] is not None:
                st.write("**Matrice de corrélation (lignes complètes) :**")
                st.dataframe(pd.DataFrame(wf["corr_mat"], index=num_cols, columns=num_cols), use_container_width=True)
                st.write("**VIF :**", handoff["anomalies_and_multicollinearity"]["vif"])
                if handoff["anomalies_and_multicollinearity"].get("vif_warning"):
                    st.warning(handoff["anomalies_and_multicollinearity"]["vif_warning"])
        else:
            st.info("Aucune colonne numérique disponible.")

    with tab_prep:
        if wf["X_train_preview"] is not None:
            prep_info = handoff["preprocessing_and_anti_leakage"]
            s1, s2, s3 = st.columns(3)
            s1.metric("Shape X_train transformé", str(tuple(prep_info["train_shape"])))
            s2.metric("Shape X_test transformé", str(tuple(prep_info["test_shape"])))
            s3.metric("Doublons inter-splits", prep_info["duplicate_overlap_count"])
            st.write("**Aperçu X_train transformé (5 premières lignes) :**")
            st.dataframe(pd.DataFrame(wf["X_train_preview"]), use_container_width=True)
        else:
            st.warning("Au moins 4 lignes sont nécessaires pour exécuter le split train/test.")


render()
