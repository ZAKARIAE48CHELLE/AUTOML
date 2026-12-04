# 01 — Vision, périmètre et architecture de AI Studio

## 1. Vision

AI Studio est une plateforme web intelligente permettant à des utilisateurs de différents niveaux de réaliser un projet de Machine Learning ou Deep Learning de bout en bout : import, compréhension de l'objectif, diagnostic des données, EDA, préparation, sélection de modèles, configuration, entraînement, évaluation, comparaison, explication et export.

La plateforme doit être pédagogique, transparente, extensible et reproductible. Elle ne doit pas être un simple bouton « entraîner » et ne doit pas laisser un LLM exécuter du code sans contrôle.

Trois fonctionnalités différenciantes sont incluses dans la vision cible :
- constructeur visuel de pipelines ;
- assistant IA de recherche et de diagnostic ;
- export complet de projets reproductibles.

## 2. Profils et modes

### Profils
- Débutant/étudiant : parcours guidé, explications, valeurs par défaut et visualisations.
- Intermédiaire : choix de modèles, variables, transformations et paramètres.
- Data scientist/chercheur : pipelines personnalisés, diagnostics, comparaison et export du code.
- Administrateur : utilisateurs, ressources, sécurité, catalogue et exécutions.

### Modes
1. **Automatique** : le système propose un workflow ; les décisions critiques restent soumises à approbation.
2. **Guidé** : recommandations IA avec choix explicites de l'utilisateur.
3. **Expert** : personnalisation approfondie et contrôle du pipeline.

Changer de mode doit préserver la configuration du projet.

## 3. Fonctionnalités du cahier des charges

### Données et projets
- F01 : comptes, authentification, espaces projet et accès.
- F02 : import tabulaire CSV/XLSX, aperçu, schéma, métadonnées et versions.
- F03 : objectif en langage naturel, type de tâche et cible proposés.
- F04 : extension image, texte et séries temporelles (P2).
- F05 : conservation des données et artefacts avec quotas/rétention.

### Compréhension et préparation
- F06 : profilage des types, dimensions, distributions, valeurs manquantes, doublons, déséquilibres et anomalies.
- F07 : EDA interactive : histogrammes, corrélations, dispersions et rapports.
- F08 : propositions d'imputation, encodage, normalisation, filtrage et sélection.
- F09 : alertes de fuite, variables postérieures à la cible, doublons inter-ensembles et risques temporels.
- F10 : versionnement, annulation et reproduction des transformations.

### Modèles et entraînement
- F11 : catalogue par tâche, compatibilités, dépendances, entrées, coûts et limites.
- F12 : recommandations explicables et comparaison à une baseline.
- F13 : sélection manuelle et hyperparamètres typés, bornés et validés.
- F14 : entraînement asynchrone, progression, logs, statut, interruption et erreurs.
- F15 : tuning sous budget (P2).
- F16 : évaluation adaptée à la tâche et comparaison de runs.
- F17 : explicabilité, matrices d'erreur, importance et avertissements (P2).
- F18 : plugins approuvés en environnement isolé (P2).

### IA et orchestration
- F19 : comprendre une demande et produire un plan ML structuré.
- F20 : orchestrer profilage, EDA, préparation, entraînement, évaluation et rapports.
- F21 : validation humaine avant cible, suppression de colonnes, entraînement coûteux, installation et déploiement.
- F22 : réponses appuyées sur résultats traçables ; incertitudes explicites.
- F23 : diagnostic des résultats médiocres et proposition d'expériences (P2).

### Fonctionnalités différenciantes
- F24 : constructeur visuel de pipelines.
- F25 : génération d'un pipeline visuel depuis le langage naturel, avec édition humaine bidirectionnelle.
- F26 : assistant de recherche sur expériences, métriques, variables, surapprentissage et alternatives.
- F27 : export reproductible : code, configuration, dépendances, transformations, scripts, métriques et rapport.
- F28 : historique des expériences, provenance des fichiers et rechargement des configurations.

### Exploitation
- F29 : téléchargement des modèles, résultats, graphiques et rapports.
- F30 : prédiction sur nouvelles données avec contrôle de schéma et prétraitement identique.
- F31/F32 : API d'inférence et monitoring de production en évolutions ultérieures.

## 4. Architecture logique

Flux fonctionnel :

`Interface Web ↔ API projets/expériences ↔ Orchestrateur IA & moteur de workflows ↔ Services typés ↔ File de jobs/workers isolés ↔ Stockage`

Services typés :
- ingestion et validation ;
- profilage et EDA ;
- transformations ;
- visualisation ;
- catalogue de modèles ;
- entraînement ;
- évaluation ;
- export.

Technologies candidates du cahier des charges (à confirmer, pas des décisions définitives) :
- Frontend : React + TypeScript, Plotly, bibliothèque de graphe.
- API : FastAPI, contrats Pydantic, moteur de workflows typés ; LangGraph facultatif.
- ML/DL : scikit-learn, XGBoost, LightGBM, PyTorch ; AutoGluon optionnel.
- Optimisation/suivi : Optuna, MLflow.
- Exécution : Celery + Redis, workers conteneurisés, allocation CPU/GPU.
- Persistance : PostgreSQL pour métadonnées, MinIO/S3 pour fichiers et modèles.
- LLM : adaptateur local ou hébergé selon confidentialité, coûts et capacités.

Les « agents » sont d'abord des rôles logiques ou outils spécialisés coordonnés par un orchestrateur. Des agents LLM autonomes ne sont ajoutés que si leur utilité est mesurée.

## 5. Principes scientifiques non négociables

1. Définir le protocole de validation avant le prétraitement.
2. Ajuster imputation, encodage, normalisation et sélection sur le train de chaque pli uniquement.
3. Garder un test final isolé, non utilisé pour le choix du modèle ou le tuning.
4. Comparer les modèles sur le même protocole de split.
5. Utiliser des métriques adaptées à la tâche et conserver une baseline.
6. Afficher les avertissements ; une métrique n'est jamais une garantie de performance future.

## 6. Exigences non fonctionnelles

- Sécurité : isolation des utilisateurs, secrets hors code, contrôle d'accès, validation des fichiers et sandbox.
- Confidentialité : pas d'envoi de données privées à un LLM externe sans consentement/configuration adaptée.
- Reproductibilité : versions de données/code, seed, environnement, paramètres, transformations, splits et métriques journalisés.
- Fiabilité : états explicites des jobs, reprise contrôlée, annulation et prévention des doublons.
- Performance : limites de taille, travaux lourds hors processus API.
- Ressources : quotas CPU/RAM/GPU, durée, stockage et garde-fous budgétaires.
- Observabilité : logs structurés, métriques et audit des actions IA.

## 7. Règle de communication du LLM

Distinguer systématiquement :
- ce qui est implémenté et confirmé ;
- ce qui est spécifié dans le cahier des charges ;
- ce qui est proposé ;
- ce qui reste à arbitrer.

Ne jamais affirmer qu'une technologie candidate ou une fonctionnalité P2/P3 est déjà déployée sur la seule base du cahier des charges.
