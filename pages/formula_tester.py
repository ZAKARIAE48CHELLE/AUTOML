"""Page 3 — Formula Tester: interactive execution and numerical verification of E1 formulas."""
from __future__ import annotations

import json
import streamlit as st

from core.database import DatabaseManager
from core.formula_engine import ALGORITHM_REGISTRY, compute_oracle, execute_algorithm
from core.result_comparator import compare_results


def render() -> None:
    db: DatabaseManager = st.session_state["db"]
    st.title("🧮 Formula Tester — Testeur Interactif de Formules")

    algos = [a for a in db.get_algorithms(status="IMPLEMENTED") if a["name"] in ALGORITHM_REGISTRY]
    algo_map = {a["name"]: a for a in algos}

    selected_name = st.selectbox("Sélectionner une formule / un algorithme implémenté", list(algo_map.keys()))
    algo = algo_map[selected_name]
    reg_entry = ALGORITHM_REGISTRY[selected_name]

    st.markdown(f"**Catégorie :** {algo['category']} | **Module :** `{algo['python_module']}.{algo['python_function']}`")
    st.markdown(f"**Description :** {algo['description']}")
    st.code(algo["formula"], language="text")
    with st.expander("Hypothèses et limites"):
        st.markdown(f"- **Hypothèses :** {algo['assumptions']}")
        st.markdown(f"- **Limites :** {algo['limitations']}")

    c1, c2 = st.columns(2)
    with c1:
        default_json = json.dumps(reg_entry["default_input"], indent=2, ensure_ascii=False)
        raw_input = st.text_area("Données d'entrée et paramètres (JSON)", value=default_json, height=200)
    with c2:
        tol_abs = st.number_input("Tolérance absolue", value=1e-9, format="%.2e")
        tol_rel = st.number_input("Tolérance relative", value=1e-6, format="%.2e")
        use_oracle = st.checkbox(
            "Calculer le résultat attendu via l'oracle mathématique indépendant",
            value=reg_entry.get("oracle") is not None,
            disabled=reg_entry.get("oracle") is None,
        )
        manual_expected_raw = st.text_area(
            "Ou saisir un résultat attendu (JSON)",
            value="" if reg_entry.get("oracle") is not None else "null",
            height=90,
            disabled=use_oracle,
        )

    if st.button("▶️ Exécuter et vérifier la formule", type="primary"):
        try:
            input_data = json.loads(raw_input)
        except json.JSONDecodeError as exc:
            st.error(f"JSON d'entrée invalide : {exc}")
            return

        try:
            actual = execute_algorithm(selected_name, input_data)
        except Exception as exc:
            st.error(f"Erreur d'exécution ({type(exc).__name__}) : {exc}")
            return

        expected = None
        if use_oracle and reg_entry.get("oracle") is not None:
            expected = compute_oracle(selected_name, input_data)
        elif manual_expected_raw.strip():
            try:
                expected = json.loads(manual_expected_raw)
            except json.JSONDecodeError as exc:
                st.error(f"JSON attendu invalide : {exc}")
                return

        r1, r2 = st.columns(2)
        r1.subheader("Résultat obtenu (E1)")
        r1.json({"result": actual})

        r2.subheader("Résultat attendu (Oracle / Référence)")
        r2.json({"expected": expected})

        if expected is not None:
            outcome = compare_results(actual, expected, tolerance_absolute=tol_abs, tolerance_relative=tol_rel)
            m1, m2, m3 = st.columns(3)
            m1.metric("Statut", outcome.status)
            m2.metric("Erreur absolue", f"{outcome.absolute_error:.3e}" if outcome.absolute_error is not None else "N/A")
            m3.metric("Erreur relative", f"{outcome.relative_error:.3e}" if outcome.relative_error is not None else "N/A")
            if outcome.status == "PASS":
                st.success(outcome.detail)
            else:
                st.error(outcome.detail)
        else:
            st.info("Aucun oracle automatique ni valeur attendue fournie — résultat affiché sans verdict PASS/FAIL.")


render()
