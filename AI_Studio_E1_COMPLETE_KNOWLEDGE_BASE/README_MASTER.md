# AI Studio — E1 Complete Knowledge Base v2.0

Unification des trois archives précédentes, avec conservation des contenus d'origine et ajout d'une référence E1 transversale.

## Sources intégrées
- Knowledge Base initiale : `AI_Studio_LLM_Knowledge_Base.zip`
- Dataset SFT initial : `AI_Studio_SFT_Finetuning_Dataset_v1.zip`
- Pack d'algorithmes Python : `AI_Studio_E1_Algorithms_Pack_v1.zip`

## Organisation
- `01_KNOWLEDGE_BASE_ORIGINALE/` — documentation LLM originale (copie fidèle).
- `02_ALGORITHMES_PYTHON_ORIGINAUX/` — code, dépendances, docs et tests unitaires (copie fidèle).
- `03_DATASET_SFT_ORIGINAL/` — JSONL train/validation/test et métadonnées (copie fidèle).
- `04_E1_REFERENCE_COMPLETE/` — nouveau référentiel : catalogue modèles, tests par famille, métriques, corrélations, preprocessing, split/leakage, qualité et guide de décision LLM.
- `05_MANIFESTES_ET_CONTROLES/` — catalogue RAG et vérification du SFT.

## Taille du SFT source
- train: 220 exemples
- validation: 27 exemples
- test: 28 exemples
- total: 275 exemples

## Installation des algorithmes
Voir `02_ALGORITHMES_PYTHON_ORIGINAUX/AI_Studio_E1_Algorithms/README.md`.
Depuis ce dossier :
```bash
pip install -r requirements.txt
pytest -q
```

## Pour le LLM
Indexer `04_E1_REFERENCE_COMPLETE/` et les documents Markdown de `01_KNOWLEDGE_BASE_ORIGINALE/`.
Ne pas mélanger le JSONL SFT avec les documents de vérité RAG. Le SFT sert à apprendre le comportement ; le RAG fournit les connaissances versionnées ; les outils Python font les calculs.

## Périmètre et transparence
Le catalogue de modèles est une référence de recommandation et de tests, pas une déclaration que tous les modèles sont déjà installés ou opérationnels. Les modèles DL image/texte et séries temporelles sont marqués comme extensions à spécifier selon le cahier des charges. Les compléments techniques sont explicitement distingués du rapport E1.
