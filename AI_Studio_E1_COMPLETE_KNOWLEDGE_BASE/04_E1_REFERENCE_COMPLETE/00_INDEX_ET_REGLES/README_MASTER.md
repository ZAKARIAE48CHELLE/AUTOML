# AI Studio — E1 Complete Knowledge Base

**Version documentaire :** 2.0  
**Module :** E1 — Data Intelligence & Pipeline Engineering  
**Langue :** français  
**Usage :** référence technique complète pour RAG, assistant LLM, développeurs E1 et intégration avec E2/E3/E4.

## 1. Ce que contient cette release

- `01_KNOWLEDGE_BASE_ORIGINALE/` : les 16 fichiers exacts du ZIP Knowledge Base initial.
- `02_ALGORITHMES_PYTHON_ORIGINAUX/` : les implémentations Python, documentations et tests du ZIP Algorithm Pack initial.
- `03_DATASET_SFT_ORIGINAL/` : les fichiers JSONL et métadonnées du ZIP SFT initial, sans altération.
- `04_E1_REFERENCE_COMPLETE/` : la nouvelle référence structurée : familles de modèles, formules, hypothèses, cas d'usage, tests/diagnostics, métriques, corrélations, prétraitement, limites et protocoles de décision.
- `05_MANIFESTES_ET_CONTROLES/` : manifestes, empreintes et consignes d'indexation.

## 2. Périmètre E1

E1 comprend la compréhension des données, le profilage, l'EDA, la qualité, la préparation, les corrélations, les stratégies de split, l'anti-leakage, la recommandation raisonnée des familles de modèles, et les contrats qui permettent à E2 d'entraîner et d'évaluer.

Le cahier des charges AI Studio place l'entraînement détaillé dans le service/worker ML (E2) et l'orchestration IA dans E3. La référence modèle ci-dessous sert donc à **préparer et recommander correctement** les modèles, et à définir les tests de diagnostic et d'évaluation attendus ; elle ne signifie pas que chaque algorithme est déjà implémenté dans E1.

## 3. Légende de provenance — obligatoire

Chaque information de la référence complète doit être interprétée selon son statut :

- **[SOURCE-E1]** : explicitement présent dans le rapport E1 fourni.
- **[CAHIER-DES-CHARGES]** : exigence ou cadrage du cahier des charges AI Studio.
- **[COMPLÉMENT-TECHNIQUE]** : connaissance technique ajoutée pour rendre la base opérationnelle ; à valider par l'équipe et à relier à une source primaire avant publication académique.
- **[HEURISTIQUE]** : seuil ou règle pratique, jamais une loi universelle.
- **[À-IMPLÉMENTER]** : décrit mais ne doit pas être présenté comme disponible dans le code actuel.

Les seuils de projet E1 ne doivent jamais être transformés en lois statistiques universelles.

## 4. Règle d'or du pipeline

**Ingestion → validation → profilage/EDA → choix et confirmation de la cible → contrôle des groupes/temps/doublons → split → fit du prétraitement sur train uniquement → transform validation/test → entraînement (E2) → évaluation → rapport.**

Il est interdit de fitter un imputer, scaler, encodeur, sélecteur ou transformateur sur l'ensemble complet avant le split.

## 5. Contrat de réponse du LLM

Pour chaque question technique, le LLM doit retrouver et fournir :
1. le type de tâche et le contexte de données ;
2. la méthode ou famille de modèles adaptée ;
3. l'intuition et les conditions d'application ;
4. la formule mathématique et la définition des symboles ;
5. les hypothèses ;
6. les tests de diagnostic/validation applicables ;
7. les métriques adaptées ;
8. les limites, risques et cas où la méthode échoue ;
9. le cas d'usage concret ;
10. la preuve/calcul attendu d'un outil déterministe ;
11. le statut [SOURCE-E1], [CAHIER-DES-CHARGES], [COMPLÉMENT-TECHNIQUE], [HEURISTIQUE] ou [À-IMPLÉMENTER].

Le LLM explique et orchestre. Les services calculent. Le LLM ne fabrique jamais un chiffre, une corrélation, un test, un score ou un résultat d'entraînement.

## 6. Ce que signifie « test applicable à un modèle »

Ne pas confondre :
- **test unitaire logiciel** : vérifier que le code et les sorties respectent le contrat ;
- **diagnostic statistique** : vérifier les hypothèses du modèle (résidus, colinéarité, calibration, etc.) ;
- **validation prédictive** : CV, hold-out, test final et métriques ;
- **test de robustesse** : stabilité aux seeds, aux sous-groupes, aux perturbations et aux données manquantes ;
- **test anti-leakage** : vérifier qu'aucune information du futur/test ne contamine l'entraînement.

Un test statistique n'est pas automatiquement une condition de rejet du modèle. Interpréter les hypothèses et la taille d'échantillon.

## 7. Ordre de lecture et récupération RAG

1. Ce README master.
2. `01_TYPES_DE_TACHES_ET_MODELES/01_CATALOGUE_MODELES.md`
3. `02_TESTS_ET_EVALUATION/02_MATRICE_TESTS_MODELES.md`
4. `03_CORRELATIONS_ET_SELECTION/03_CORRELATION_FEATURE_SELECTION.md`
5. les documents de préparation, split et qualité.
6. les documents originaux Knowledge Base et Algorithm Pack pour détails et code.
7. SFT séparément pour apprendre le comportement, pas comme source de vérité des formules.

## 8. Règle de sécurité RAG/SFT

Ne pas indexer les JSONL SFT dans le même corpus que les documents de vérité sans métadonnées distinctes. Les exemples SFT peuvent contenir des formulations simplifiées ; en cas de divergence, les documents E1 versionnés et les résultats outils priment. Utiliser les splits train/validation/test uniquement pour le fine-tuning et l'évaluation du comportement.

## 9. Source de vérité et limites

Sources fournies :
- Cahier_des_charges_Plateforme_IA_ML_DL.pdf, version de concertation 0.1 du 29 octobre 2026.
- Rapport_E1_Fondements_mathematiques_LaTeX.pdf, version 1.1 du 12 novembre 2026.
- ZIP Knowledge Base v1.
- ZIP SFT v1.
- ZIP Algorithm Pack v1.

Le rapport E1 signale que les DOI doivent être vérifiés avant diffusion. Les choix encore soumis à validation collective sont signalés comme tels.
