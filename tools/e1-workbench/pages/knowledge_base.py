"""Page 2 — Knowledge Base: browse E1 documents, formulas, FTS5 search, and SFT corpus."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core.database import DatabaseManager
from core.knowledge_loader import import_reference_documents, load_sft_examples


def render() -> None:
    db: DatabaseManager = st.session_state["db"]
    st.title("📚 Base de Connaissances E1 (SQLite + FTS5)")

    tab_algos, tab_docs, tab_add, tab_sft = st.tabs(
        [
            "Catalogue & Formules",
            "Documents de référence",
            "Importer / Ajouter un document",
            "Corpus SFT (Exemples)",
        ]
    )

    with tab_algos:
        c1, c2, c3 = st.columns([2, 1, 1])
        query = c1.text_input("Rechercher une formule ou un algorithme (FTS5)", placeholder="Ex: Welford, Pearson, Box-Cox...")
        all_algos = db.get_algorithms()
        categories = ["Toutes"] + sorted({a["category"] for a in all_algos})
        sel_cat = c2.selectbox("Catégorie", categories)
        sel_status = c3.selectbox("Statut d'implémentation", ["Tous", "IMPLEMENTED", "THEORETICAL_REFERENCE", "EXTENSION"])

        algos = db.search_algorithms(query) if query.strip() else all_algos
        if sel_cat != "Toutes":
            algos = [a for a in algos if a["category"] == sel_cat]
        if sel_status != "Tous":
            algos = [a for a in algos if a["implementation_status"] == sel_status]

        st.caption(f"{len(algos)} algorithme(s) trouvé(s)")
        for algo in algos:
            badge = "✅ IMPLEMENTED" if algo["implementation_status"] == "IMPLEMENTED" else f"📘 {algo['implementation_status']}"
            with st.expander(f"{algo['name']} — {algo['category']} [{badge}]"):
                st.markdown(f"**Description :** {algo['description']}")
                st.code(algo["formula"], language="text")
                col_a, col_b = st.columns(2)
                col_a.markdown(f"**Hypothèses :** {algo['assumptions'] or '—'}")
                col_b.markdown(f"**Limites :** {algo['limitations'] or '—'}")
                if algo.get("python_module"):
                    st.caption(f"Implémentation : `{algo['python_module']}.{algo['python_function']}`")
                if algo.get("reference_source_file"):
                    st.caption(f"Document source : `{algo['reference_source_file']}`")

    with tab_docs:
        c1, c2 = st.columns([2, 1])
        doc_query = c1.text_input("Rechercher dans les documents (FTS5)", placeholder="Ex: leakage, Welford, DKW...")
        all_docs = db.get_documents()
        doc_cats = ["Toutes"] + sorted({d["category"] for d in all_docs})
        sel_doc_cat = c2.selectbox("Source", doc_cats)

        docs = db.search_documents(doc_query) if doc_query.strip() else all_docs
        if sel_doc_cat != "Toutes":
            docs = [d for d in docs if d["category"] == sel_doc_cat]

        if not docs:
            st.warning("Aucun document correspondant.")
        else:
            doc_titles = {f"[{d['category']}] {d['title']} ({d['source_file']})": d for d in docs}
            chosen = st.selectbox("Sélectionner un document", list(doc_titles.keys()))
            doc = doc_titles[chosen]
            st.caption(f"Fichier source : `{doc['source_file']}` | Importé le : {doc['created_at']}")
            st.markdown(doc["content"])

    with tab_add:
        st.subheader("Synchronisation avec l'archive E1")
        if st.button("🔄 Ré-importer les documents de référence dans SQLite"):
            counts = import_reference_documents(db)
            st.success(f"Importation terminée : {counts}")

        st.markdown("---")
        st.subheader("Ajouter un document Markdown ou TXT")
        with st.form("add_doc_form"):
            new_title = st.text_input("Titre du document")
            new_cat = st.text_input("Catégorie", value="CUSTOM_DOC")
            uploaded = st.file_uploader("Fichier .md ou .txt", type=["md", "txt"])
            manual_text = st.text_area("Ou saisir le contenu directement", height=150)
            submitted = st.form_submit_button("Enregistrer dans SQLite")
            if submitted:
                content = uploaded.read().decode("utf-8", errors="replace") if uploaded else manual_text
                if not new_title.strip() or not content.strip():
                    st.error("Le titre et le contenu sont obligatoires.")
                else:
                    src = uploaded.name if uploaded else f"custom/{new_title.strip().replace(' ', '_')}.md"
                    db.upsert_document(new_title.strip(), new_cat.strip() or "CUSTOM_DOC", src, content)
                    st.success(f"Document '{new_title}' enregistré dans SQLite.")

    with tab_sft:
        st.warning(
            "Le dataset SFT est présenté uniquement comme corpus d'exemples conversationnels. "
            "Il ne constitue pas une source de vérité mathématique."
        )
        split = st.selectbox("Split SFT", ["train", "validation", "test"])
        examples = load_sft_examples(split=split, limit=25)
        st.caption(f"{len(examples)} exemples chargés depuis `{split}.jsonl`")
        if examples:
            idx = st.slider("Index de l'exemple", 0, len(examples) - 1, 0)
            st.json(examples[idx])


render()
