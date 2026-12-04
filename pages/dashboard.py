"""Page 1 — Dashboard: global E1 validation metrics and Matplotlib charts."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core.database import DatabaseManager
from core.test_runner import execute_test_suite


def render() -> None:
    db: DatabaseManager = st.session_state["db"]
    st.title("📊 Dashboard de Validation — Module E1")
    st.markdown(
        "Vue d'ensemble de la conformité mathématique des algorithmes **AI Studio — E1** "
        "(données issues de `e1_test_knowledge.db`)."
    )

    col_btn, _ = st.columns([1, 3])
    with col_btn:
        if st.button("▶️ Exécuter toute la suite de tests", type="primary", use_container_width=True):
            with st.spinner("Exécution de la suite de validation..."):
                summary = execute_test_suite(db)
            st.success(
                f"Exécution #{summary['run_id']} terminée : "
                f"{summary['passed_tests']}/{summary['total_tests']} PASS."
            )

    stats = db.get_dashboard_stats()
    latest = stats["latest_run"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Algorithmes catalogués", stats["total_algorithms"], f"{stats['implemented_algorithms']} implémentés")
    c2.metric("Documents de référence", stats["total_documents"])
    c3.metric("Cas de test actifs", stats["total_test_cases"])
    c4.metric("Conformité globale", f"{stats['pass_rate_pct']:.1f} %")

    if not latest:
        st.info("Aucune exécution enregistrée. Cliquez sur **Exécuter toute la suite de tests** pour démarrer.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tests exécutés (Run #" + str(latest["id"]) + ")", latest["total_tests"])
    k2.metric("PASS", latest["passed_tests"])
    k3.metric("FAIL", latest["failed_tests"])
    k4.metric("ERROR / SKIP", latest["error_tests"] + latest["skipped_tests"])

    results = db.get_test_results(test_run_id=latest["id"])
    df_res = pd.DataFrame(results)

    st.markdown("---")
    g1, g2 = st.columns(2)

    with g1:
        st.subheader("Répartition des statuts (dernière exécution)")
        counts = df_res["status"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.6))
        colors = {
            "PASS": "#2e7d32",
            "FAIL": "#c62828",
            "ERROR": "#ef6c00",
            "SKIPPED": "#757575",
            "NOT IMPLEMENTED": "#546e7a",
        }
        bar_colors = [colors.get(s, "#1976d2") for s in counts.index]
        ax.bar(counts.index, counts.values, color=bar_colors)
        ax.set_ylabel("Nombre de tests")
        ax.set_title(f"Run #{latest['id']}")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with g2:
        st.subheader("Conformité par catégorie")
        cat_df = (
            df_res.assign(is_pass=(df_res["status"] == "PASS").astype(int))
            .groupby("algorithm_category")["is_pass"]
            .agg(["sum", "count"])
        )
        cat_df["rate"] = 100.0 * cat_df["sum"] / cat_df["count"]
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.barh(cat_df.index, cat_df["rate"], color="#1565c0")
        ax.set_xlim(0, 105)
        ax.set_xlabel("Taux de conformité (%)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    g3, g4 = st.columns(2)
    with g3:
        st.subheader("Conformité par algorithme")
        algo_df = (
            df_res.assign(is_pass=(df_res["status"] == "PASS").astype(int))
            .groupby("algorithm_name")["is_pass"]
            .agg(["sum", "count"])
        )
        algo_df["rate"] = 100.0 * algo_df["sum"] / algo_df["count"]
        st.dataframe(
            algo_df.rename(columns={"sum": "PASS", "count": "Total", "rate": "Conformité (%)"}),
            use_container_width=True,
            height=300,
        )

    with g4:
        st.subheader("Historique des exécutions")
        runs = db.get_test_runs(limit=20)
        if runs:
            runs_df = pd.DataFrame(runs).sort_values("id")
            runs_df["rate"] = runs_df.apply(
                lambda r: 100.0 * r["passed_tests"] / r["total_tests"] if r["total_tests"] else 0.0,
                axis=1,
            )
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.plot(runs_df["id"].astype(str), runs_df["rate"], marker="o", color="#2e7d32")
            ax.set_ylim(0, 105)
            ax.set_xlabel("Run ID")
            ax.set_ylabel("Conformité (%)")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


render()
