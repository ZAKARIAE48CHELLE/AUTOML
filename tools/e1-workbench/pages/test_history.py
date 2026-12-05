"""Page 6 — Test History: inspect, filter, compare runs, and export CSV/JSON."""
from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from core.database import DatabaseManager


def render() -> None:
    db: DatabaseManager = st.session_state["db"]
    st.title("🕒 Test History — Historique des Exécutions")

    runs = db.get_test_runs(limit=50)
    if not runs:
        st.info("Aucune exécution enregistrée dans SQLite.")
        return

    runs_df = pd.DataFrame(runs)
    st.subheader("Exécutions enregistrées")
    st.dataframe(runs_df, use_container_width=True)

    run_ids = [r["id"] for r in runs]
    sel_run_id = st.selectbox("Consulter les résultats de l'exécution #", run_ids)
    results = db.get_test_results(test_run_id=sel_run_id)
    df_res = pd.DataFrame(results)

    c1, c2 = st.columns(2)
    algo_filter = c1.selectbox("Filtrer par algorithme", ["Tous"] + sorted(df_res["algorithm_name"].unique().tolist()))
    status_filter = c2.selectbox("Filtrer par statut", ["Tous", "PASS", "FAIL", "ERROR", "SKIPPED", "NOT IMPLEMENTED"])

    filtered = df_res.copy()
    if algo_filter != "Tous":
        filtered = filtered[filtered["algorithm_name"] == algo_filter]
    if status_filter != "Tous":
        filtered = filtered[filtered["status"] == status_filter]

    st.dataframe(
        filtered[
            [
                "algorithm_name",
                "test_name",
                "test_category",
                "status",
                "absolute_error",
                "relative_error",
                "execution_time_ms",
                "error_message",
            ]
        ],
        use_container_width=True,
    )

    e1, e2 = st.columns(2)
    e1.download_button(
        "⬇️ Exporter en CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name=f"e1_run_{sel_run_id}_results.csv",
        mime="text/csv",
    )
    e2.download_button(
        "⬇️ Exporter en JSON",
        data=json.dumps(filtered.to_dict(orient="records"), indent=2, ensure_ascii=False, default=str).encode("utf-8"),
        file_name=f"e1_run_{sel_run_id}_results.json",
        mime="application/json",
    )

    if len(run_ids) >= 2:
        st.markdown("---")
        st.subheader("Comparer deux exécutions")
        cmp_a, cmp_b = st.columns(2)
        run_a = cmp_a.selectbox("Exécution A", run_ids, index=0, key="cmp_a")
        run_b = cmp_b.selectbox("Exécution B", run_ids, index=1, key="cmp_b")
        res_a = {r["test_name"]: r["status"] for r in db.get_test_results(test_run_id=run_a)}
        res_b = {r["test_name"]: r["status"] for r in db.get_test_results(test_run_id=run_b)}
        all_names = sorted(set(res_a) | set(res_b))
        diffs = [
            {"Test": n, f"Run #{run_a}": res_a.get(n, "—"), f"Run #{run_b}": res_b.get(n, "—")}
            for n in all_names
            if res_a.get(n) != res_b.get(n)
        ]
        if diffs:
            st.dataframe(pd.DataFrame(diffs), use_container_width=True)
        else:
            st.success(f"Aucune régression ou différence entre Run #{run_a} et Run #{run_b}.")

    ds_vals = db.get_dataset_validations(limit=20)
    if ds_vals:
        st.markdown("---")
        st.subheader("Historique des Datasets validés (Handoff E1 → E2)")
        ds_df = pd.DataFrame(ds_vals)[
            ["id", "dataset_name", "n_rows", "n_columns", "detected_task", "quality_score", "passed_checks", "total_checks", "created_at"]
        ]
        st.dataframe(ds_df, use_container_width=True)


render()
