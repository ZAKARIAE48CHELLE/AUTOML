"""Main Streamlit entry point for AI Studio E1 Validation Workbench."""
from __future__ import annotations

import streamlit as st

from core.database import DatabaseManager
from core.knowledge_loader import initialize_knowledge_base

st.set_page_config(
    page_title="AI Studio — E1 Validation Workbench",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_db() -> DatabaseManager:
    """Return singleton DatabaseManager and ensure knowledge base is initialized."""
    db = DatabaseManager()
    stats = db.get_dashboard_stats()
    if stats["total_algorithms"] == 0 or stats["total_documents"] == 0:
        initialize_knowledge_base(db)
    return db


def main() -> None:
    db = get_db()
    st.session_state["db"] = db

    pages = [
        st.Page("pages/dashboard.py", title="Dashboard", icon="📊", default=True),
        st.Page("pages/knowledge_base.py", title="Knowledge Base", icon="📚"),
        st.Page("pages/formula_tester.py", title="Formula Tester", icon="🧮"),
        st.Page("pages/algorithm_tester.py", title="Algorithm Tester", icon="⚙️"),
        st.Page("pages/dataset_testing.py", title="Dataset Testing", icon="📂"),
        st.Page("pages/test_history.py", title="Test History", icon="🕒"),
        st.Page("pages/validation_report.py", title="Validation Report", icon="📄"),
    ]

    with st.sidebar:
        st.title("AI Studio — E1")
        st.caption("Data Intelligence & Pipeline Engineering")
        st.markdown("---")
        stats = db.get_dashboard_stats()
        st.metric("Algorithmes E1", stats["total_algorithms"])
        st.metric("Cas de test actifs", stats["total_test_cases"])
        st.caption(f"SQLite FTS5 : {'Actif' if db.fts5_enabled else 'Fallback LIKE'}")

    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
