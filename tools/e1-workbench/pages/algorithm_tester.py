"""Page 4 — Algorithm Tester: run individual, per-algorithm, or per-category test suites."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core.database import DatabaseManager
from core.test_runner import execute_test_suite, run_single_test_case


def render() -> None:
    db: DatabaseManager = st.session_state["db"]
    st.title("⚙️ Algorithm Tester — Exécution des Tests de Référence")

    algos = db.get_algorithms()
    categories = sorted({a["category"] for a in algos})

    mode = st.radio(
        "Portée d'exécution",
        ["Par algorithme", "Par catégorie", "Cas de test individuel"],
        horizontal=True,
    )

    if mode == "Par algorithme":
        algo_names = [a["name"] for a in algos]
        sel_algo = st.selectbox("Algorithme", algo_names)
        algo_obj = next(a for a in algos if a["name"] == sel_algo)
        cases = db.get_test_cases(algorithm_id=algo_obj["id"])
        st.caption(f"Statut : `{algo_obj['implementation_status']}` | {len(cases)} cas de test enregistrés")

        if st.button("▶️ Lancer tous les tests de cet algorithme", type="primary"):
            summary = execute_test_suite(db, algorithm_id=algo_obj["id"], only_enabled=False)
            st.success(
                f"Run #{summary['run_id']} : {summary['passed_tests']}/{summary['total_tests']} PASS "
                f"(FAIL={summary['failed_tests']}, ERROR={summary['error_tests']}, SKIP/NI={summary['skipped_tests']})"
            )
            st.dataframe(pd.DataFrame(summary["results"]), use_container_width=True)
        elif cases:
            st.dataframe(pd.DataFrame(cases)[["id", "test_name", "test_category", "difficulty", "expected_result"]], use_container_width=True)

    elif mode == "Par catégorie":
        sel_cat = st.selectbox("Catégorie", categories)
        cases = db.get_test_cases(category=sel_cat)
        st.caption(f"{len(cases)} cas de test dans la catégorie '{sel_cat}'")
        if st.button("▶️ Lancer tous les tests de cette catégorie", type="primary"):
            summary = execute_test_suite(db, category=sel_cat, only_enabled=False)
            st.success(
                f"Run #{summary['run_id']} : {summary['passed_tests']}/{summary['total_tests']} PASS"
            )
            st.dataframe(pd.DataFrame(summary["results"]), use_container_width=True)

    else:
        all_cases = db.get_test_cases(only_enabled=False)
        case_map = {f"[{c['algorithm_name']}] {c['test_name']}": c for c in all_cases}
        sel_label = st.selectbox("Cas de test", list(case_map.keys()))
        case = case_map[sel_label]
        st.json({"input_data": case["input_data"], "expected_result": case["expected_result"]})
        if st.button("▶️ Exécuter ce test", type="primary"):
            res = run_single_test_case(case)
            if res["status"] == "PASS":
                st.success(f"PASS ({res['execution_time_ms']} ms)")
            elif res["status"] in ("SKIPPED", "NOT IMPLEMENTED"):
                st.warning(f"{res['status']} : {res['error_message']}")
            else:
                st.error(f"{res['status']} : {res['error_message']}")
            st.json(res)


render()
