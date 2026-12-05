"""Page 7 — Validation Report: technical conformity report and export."""
from __future__ import annotations

import json
import streamlit as st

from core.database import DatabaseManager
from core.report_generator import build_validation_summary, render_markdown_report


def render() -> None:
    db: DatabaseManager = st.session_state["db"]
    st.title("📄 Rapport de Validation Technique — E1")

    runs = db.get_test_runs(limit=20)
    run_id = None
    if runs:
        run_id = st.selectbox("Exécution de référence", [r["id"] for r in runs])

    summary = build_validation_summary(db, run_id=run_id)
    md_report = render_markdown_report(summary)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Algorithmes validés", len(summary["validated_algorithms"]))
    c2.metric("Partiels / Non testés", len(summary["partial_algorithms"]))
    c3.metric("Non conformes", len(summary["non_conforming_algorithms"]))
    c4.metric("Références théoriques", len(summary["theoretical_algorithms"]))

    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Télécharger le rapport (Markdown)",
        data=md_report.encode("utf-8"),
        file_name="e1_validation_report.md",
        mime="text/markdown",
    )
    d2.download_button(
        "⬇️ Télécharger le rapport (JSON)",
        data=json.dumps(summary, indent=2, ensure_ascii=False, default=str).encode("utf-8"),
        file_name="e1_validation_report.json",
        mime="application/json",
    )

    st.markdown("---")
    st.markdown(md_report)


render()
