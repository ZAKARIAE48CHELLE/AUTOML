# AI Studio — E1 Validation Workbench

Application Streamlit locale de validation mathématique et technique des algorithmes du module **E1 — Data Intelligence & Pipeline Engineering**.

## Architecture

- `app.py` : point d'entrée Streamlit (`st.navigation`).
- `pages/` :
  - `dashboard.py` : métriques globales et graphiques Matplotlib.
  - `knowledge_base.py` : navigation et recherche plein texte SQLite FTS5 dans les documents et formules E1 + consultation du corpus SFT.
  - `formula_tester.py` : testeur interactif de formules avec oracle mathématique indépendant.
  - `algorithm_tester.py` : exécution de tests unitaires par algorithme, catégorie ou cas individuel.
  - `dataset_testing.py` : import CSV, profilage E1, détection d'anomalies et test de prétraitement anti-leakage.
  - `test_history.py` : historique SQLite, comparaison entre exécutions, export CSV/JSON.
  - `validation_report.py` : génération et export du rapport de validation technique.
- `core/` : `database.py`, `knowledge_loader.py`, `formula_engine.py`, `result_comparator.py`, `test_runner.py`, `report_generator.py`.
- `data/` : `e1_test_knowledge.db` (SQLite + FTS5) et `reference_cases.json`.
- `tests/` : suite Pytest de l'application (`test_database.py`, `test_result_comparator.py`, `test_formula_engine.py`, `test_algorithms.py`).

## Installation et exécution

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
streamlit run app.py
```
