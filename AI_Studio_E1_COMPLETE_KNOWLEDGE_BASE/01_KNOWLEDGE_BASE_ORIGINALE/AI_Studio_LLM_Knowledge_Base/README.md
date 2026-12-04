# AI Studio — Knowledge Base pour LLM

**Version :** 1.0  
**Langue :** français  
**Périmètre :** plateforme intelligente de Machine Learning et Deep Learning assistée par IA.

## Objectif du paquet

Ce dépôt fournit au LLM une documentation technique structurée pour comprendre le projet AI Studio, expliquer les méthodes utilisées, proposer des workflows et orchestrer les services spécialisés. Il est conçu comme une base documentaire de référence, exploitable en RAG et comme source de préparation de données d'instruction.

Il ne constitue **pas** à lui seul un jeu de données de fine-tuning prêt à entraîner. Les documents décrivent les connaissances et comportements attendus. Les exemples conversationnels devront être transformés en couples `instruction / réponse` ou en conversations au format du modèle choisi, puis validés.

## Sources utilisées

1. `Cahier_des_charges_Plateforme_IA_ML_DL.pdf` — cahier des charges, version 0.1 du 29 octobre 2026.
2. `Rapport_E1_Fondements_mathematiques_LaTeX.pdf` — rapport technique E1, version 1.1 du 12 novembre 2026.
3. `verification_formules.py` — prototype de comparaison des formules avec NumPy, SciPy et scikit-learn.
4. `verification_complements.py` — simulations de probabilités de contamination, allocation stratifiée et garantie DKW.

Les documents E1 contiennent des propositions et seuils de projet dont certains restent à valider collectivement. Les marqueurs de preuve `[T]`, `[R]` et `[H]` sont conservés :
- `[T]` : définition ou résultat établi ;
- `[R]` : recommandation publiée ;
- `[H]` : heuristique ou convention de conception à valider.

## Carte des documents

| Fichier | Contenu |
|---|---|
| `01_VISION_ET_ARCHITECTURE.md` | Vision, périmètre, architecture et exigences |
| `02_ROLE_LLM_ET_POLITIQUES.md` | Rôle, limites, sécurité et comportement |
| `03_INGESTION_PROFILAGE.md` | Import, validation, profilage et qualité |
| `04_EDA_STATISTIQUES.md` | Statistiques descriptives, associations et tests |
| `05_VALEURS_MANQUANTES_ANOMALIES.md` | MCAR/MAR/MNAR, Little, outliers |
| `06_PRETRAITEMENT_FORMULES.md` | Imputation, transformations, scaling, encodage |
| `07_SPLIT_ET_ANTI_LEAKAGE.md` | Split, stratification, groupes, temps et fuite |
| `08_ML_DL_SELECTION_EVALUATION.md` | Tâches, modèles, métriques et évaluation |
| `09_OPTIMISATIONS_ALGORITHMIQUES.md` | Welford, moments, matrices, DKW, cache |
| `10_REPRODUCTIBILITE_ET_GOUVERNANCE.md` | Seeds, empreintes, validation humaine et audit |
| `11_CONTRATS_OUTILS_ET_ORCHESTRATION.md` | Outils déterministes, contrats et séquence |
| `12_EXEMPLES_INSTRUCTION_LLM.md` | Exemples de comportements attendus |
| `13_GUIDE_RAG_ET_FINE_TUNING.md` | Stratégie d'utilisation de la documentation |
| `GLOSSAIRE.md` | Notations et vocabulaire commun |

## Ordre de lecture recommandé

1. Vision et architecture.
2. Rôle du LLM et politiques.
3. Contrats d'outils et orchestration.
4. Ingestion, EDA, données manquantes et anomalies.
5. Prétraitement et anti-leakage.
6. Sélection/évaluation ML-DL.
7. Optimisations et reproductibilité.
8. Exemples et guide de fine-tuning.

## Règle fondamentale du projet

Le LLM **raisonne, explique, planifie et orchestre**. Les calculs statistiques, les transformations, le découpage, l'entraînement et l'évaluation sont réalisés par des services déterministes testés. Le LLM ne doit jamais inventer un résultat de calcul ni prétendre qu'une opération a été exécutée sans retour effectif de l'outil.

## Statut des connaissances

- Les formules reprises du rapport E1 sont documentées comme spécification E1.
- Les seuils marqués `[H]` ne sont pas des lois universelles.
- Le cahier des charges est une proposition de cadrage soumise à validation collective ; les technologies et arbitrages encore ouverts ne doivent pas être présentés comme des décisions définitives.
- Les performances de benchmark du rapport E1 sont indicatives et doivent être remesurées sur la machine cible.
- Les références bibliographiques et DOI du rapport E1 sont signalés par son auteur comme devant être vérifiés avant diffusion.

## Consigne d'utilisation

Lorsqu'une question porte sur une formule, citer son nom, définir les variables, préciser les hypothèses, donner la formule, expliquer son interprétation et ses limites. Lorsqu'une question porte sur une action de pipeline, proposer un plan structuré et demander validation pour les décisions critiques.
