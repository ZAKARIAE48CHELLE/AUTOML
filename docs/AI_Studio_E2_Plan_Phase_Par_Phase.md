# AI Studio (Module E2) — Plan d'implémentation phase par phase

**Intitulé :** Service d'Entraînement de Modèles, Évaluation & Inférence (Module E2)  
**Domaine :** AutoML · Machine Learning Tabulaire · HPO (Optuna) · MLOps (MLflow) · Deep Learning  
**Type :** Projet académique PFA (5IASDT) — Microservice backend distribué  
**Langue :** Français  
**Version :** 1.1 (Revue et alignée à 100% sur les contrats partagés, les règles V1-V10 et la gouvernance)  
**Auteur / Rôle :** Étudiant E2 (Model Training & Evaluation)  

---

## 0. Vision générale et périmètre

### Résumé

Le module **E2 (Model Training & Evaluation)** est le cœur algorithmique de la plateforme **AI Studio**. Il encapsule le catalogue de modèles d'apprentissage automatique et profond, le moteur d'exécution des entraînements supervisés, la recherche bayésienne d'hyperparamètres (Optuna), le tracking d'expériences via MLflow, la confrontation des modèles au sein d'un classement objectif (*Leaderboard* avec protocole scellé), la gestion du registre de modèles (*Model Registry*) et le serveur d'inférence en temps réel.

### Problématique

Comment orchestrer, exécuter et évaluer de manière reproductible, équitable et sans fuite d'information (*data leakage*) une diversité de modèles de Machine Learning et de Deep Learning sur des données tabulaires, tout en garantissant une traçabilité intégrale des métriques et des temps de réponse d'inférence sub-milliseconde ?

### Priorités & État d'Avancement Réel

| Niveau | Fonctionnalité | Statut Réel | Livrables & Validation |
|:---|:---|:---:|:---|
| **P0 — Indispensable** | Phase 1 : Schéma PostgreSQL E2 & Persistance réelle | ✅ **100% Terminé** | `app/models.py`, `app/database.py`, tables PostgreSQL migrées |
| **P0 — Indispensable** | Phase 2 : Catalogue canonique & Couche V-Train (`POST /training/validate`) | ✅ **100% Terminé** | `/models/catalog`, validation des schémas & codes `T_*` |
| **P0 — Indispensable** | Phase 3 : Moteur d'entraînement & Empreinte scellée (`protocol_hash`) | ✅ **100% Terminé** | `app/engine/trainer.py`, calcul SHA-256 canonique |
| **P0 — Indispensable** | Phase 4 : Moteur HPO Optuna (TPE Sampler & MedianPruner) | ✅ **100% Terminé** | `/tuning/studies`, convergence multi-essais & budgets |
| **P0 — Indispensable** | Phase 5 : Traçabilité MLflow & Leaderboard objectif | ✅ **100% Terminé** | `app/tracking/mlflow_client.py`, `/experiments/compare`, rejet strict `422 PROTOCOL_MISMATCH` |
| **P0 — Indispensable** | Phase 6 : Registre de modèles & Gestion du cycle de vie | ✅ **100% Terminé** | `app/registry/service.py`, versioning séquentiel, alias `candidate`/`staging`/`production` |
| **P0 — Indispensable** | Phase 7 : Moteur d'inférence réel `/inference/predict` | ✅ **100% Terminé** | `app/inference/engine.py`, cache LRU mémoire, prédictions avec probabilités & schema warnings |
| **P1 — Recommandé** | Phase 8 : Handlers des 5 nœuds DAG d'E4 & Gouvernance (L0/L2/L3) | ✅ **100% Terminé** | 5 nœuds `train.model`, `train.tune`, `eval.compare`, `eval.final_test`, `model.register` |
| **P1 — Recommandé** | Phase 9 : Extension Deep Learning (G-DL Gate) & Paradigmes AutoML | ✅ **100% Terminé** | `app/engine/dl_models.py`, PyTorch MLP, TabPFN in-context, export TorchScript/MOJO, `GATE_DL_OPEN` |
| **P2 — Livrable** | Phase 10 : Tests d'intégration, audit de robustesse & soutenance | ✅ **100% Terminé** | 36/36 tests validés, `benchmark_performance.py` (latence P95 9.19ms), `README.md`, rapport soutenance |

---

### Périmètre des modèles et tâches supportées

1. **Classification Binaire et Multiclasse (Tabulaire) :**
   - Modèles classiques : `logistic_regression`, `random_forest`, `knn`.
   - Gradient Boosting haute performance : `gradient_boosting` (Scikit-Learn), `xgboost`, `lightgbm`, `catboost`.
2. **Régression Tabulaire :**
   - Modèles linéaires : `linear_regression`, `ridge`.
   - Modèles d'ensembles : `random_forest`, `gradient_boosting`, `xgboost`, `lightgbm`.
3. **Recommandation & Filtrage Collaboratif (Catalogue partagé) :**
   - `als`, `popularity`, `item_knn`, `svd_mf` (modalité `interactions`).
4. **Vision par Ordinateur (Catalogue partagé) :**
   - `cnn_simple` (non-DL baseline), `resnet18` (gated Deep Learning).
5. **Deep Learning Tabulaire (Sous réserve de l'ouverture de la porte G-DL) :**
   - `mlp` (Perceptron multicouche PyTorch), `tabpfn` (In-Context Foundation Model).

---

### Architecture logique du microservice E2

```mermaid
flowchart TD
    E4[Orchestrateur E4 / Requête Directe] -->|POST /training/validate| VAL[Couche de Validation E2 : Layer 'training']
    E4 -->|Dispatch train.model / train.tune L2| EXEC[Worker d'Entraînement Asynchrone]
    E4 -->|Dispatch eval.final_test L3| TEST_EXEC[Évaluateur Test Scellé]
    E1[Service E1 Data] -->|Splits & Features normalisées| EXEC
    EXEC -->|Recherche HPO bayésienne| OPTUNA[Moteur Optuna / TPE Sampler]
    EXEC -->|Entraînement supervisé| TRAIN[Scikit-Learn / XGBoost / LightGBM]
    TRAIN -->|Logs Paramètres, Métriques & Courbes| MLFLOW[MLflow Tracking Server]
    TRAIN -->|Sauvegarde Modèle Sérialisé| S3[(Stockage d'Artefacts MinIO / Local)]
    TRAIN -->|Métadonnées du Run & Protocol Hash| PG[(Base PostgreSQL ai_studio_e2)]
    PG -->|GET /experiments/compare| LB[Générateur de Leaderboard Objectif]
    S3 -->|Chargement du Modèle Enregistré| INF[Moteur d'Inférence /inference/predict]
    USER[Frontend / Consommateur API] -->|POST /inference/predict| INF
```

---

## Phase 1 — Socle architectural, base de données PostgreSQL & persistance

**Objectif :** Remplacer les structures de données en mémoire mockées (`RUNS_DB`, `JOBS_DB`, `STUDIES_DB`, `MODELS_REGISTRY`) par une persistance relationnelle robuste sur PostgreSQL (`ai_studio_e2`), tout en intégrant les liens de lignée découverts dans les écarts de contrat (`execution_id`, `workflow_version_id`, `study_id`).

### Tâches

- [X] Configurer la connexion SQLAlchemy et le pool de connexions vers `POSTGRES_DB: ai_studio_e2` dans `app/database.py`.
- [X] Concevoir les tables relationnelles dans `app/models.py` :
  - `training_jobs` : `id`, `project_id`, `status` (`queued`, `running`, `succeeded`, `failed`, `cancelled`), `progress` (0.0 à 1.0), `logs_ref`, `run_id`, `study_id`, `model_id`, `error_code`, `message`, `metrics` (JSONB), `created_at`, `updated_at`.
  - `experiment_runs` : `id`, `project_id`, `name`, `model_id`, `config_hash`, `protocol_hash`, `split_id`, `preprocess_spec_id`, `primary_metric`, `params` (JSONB), `metrics` (JSONB), `metrics_std` (JSONB), `test_metrics` (JSONB), `test_evaluated` (bool), `artifacts` (JSONB), `curve` (JSONB), `mlflow_run_id`, `execution_id`, `workflow_version_id`, `seed`, `duration_s`, `created_at`.
  - `tuning_studies` : `id`, `job_id`, `status`, `run_id`, `best_trial_n`, `best_trial_value`, `n_trials`, `created_at`.
  - `study_trials` : `id`, `study_id`, `n`, `value`, `params` (JSONB), `state` (`COMPLETE`, `PRUNED`, `FAIL`).
  - `model_registry` : `id`, `name`, `version`, `run_id`, `alias` (`candidate`, `staging`, `production`), `artifact_ref`, `input_schema` (JSONB), `environment` (JSONB), `checksum`, `test_evaluated`, `workflow_version_id`, `created_at`.
- [X] Créer le script d'initialisation et de migration de schéma (`init_db()`).
- [X] Mettre à jour `GET /health/ready` pour auditer l'état réel de la base de données.
- [X] Implémenter le filtre `GET /training/jobs?project_id=` (écart de contrat #3 résolu).

### Livrables

- `services/e2-training-service/app/database.py` consolidé.
- `services/e2-training-service/app/models.py` avec mappings ORM complets.
- `docker/postgres/init-db.sql` mis à jour pour provisionner la base `ai_studio_e2`.

**Critère de validation :** `curl http://localhost:8002/health/ready` retourne `"database": {"status": "connected"}` et les insertions/lectures survivent au redémarrage du conteneur.

---

## Phase 2 — Catalogue canonique et couche V-Train (`POST /training/validate`)

**Objectif :** Exposer dynamiquement les spécifications des algorithmes supportés et implémenter la couche de validation formelle **`training`** (Règles V4, V5, V10 de `packages/contracts/validation.json`).

### Tâches

- [X] Charger le catalogue canonique officiel partagé depuis `packages/contracts/models.json` via `app/contracts.py`.
- [X] Implémenter le filtrage dans `GET /models/catalog` :
  - Filtrage par modalité (`modality=tabular`, `modality=image`, `modality=interactions`).
  - Filtrage par tâche (`task=classification`, `task=regression`, `task=recommendation`).
  - Modalité inconnue ou sans modèle (ex: `modality=audio`) retourne une liste vide `[]`.
  - Gating des modèles Deep Learning (`deep_learning=True`) verrouillés par défaut si `GATE_DL_OPEN=false` avec drapeau `disabled=True`.
- [X] Développer la route `GET /training/resources` retournant la capacité matérielle réelle du serveur :
  - `cpu`: nombre de cœurs disponibles.
  - `gpu`: nombre de GPU détectés (0 si CPU uniquement).
  - `max_minutes`: plafond de temps autorisé par job (ex: 60).
  - `concurrency`: nombre maximal de jobs simultanés (> 0).
  - `budget_caps`: plafonds d'optimisation (ex: `{"max_trials": 100, "max_minutes": 60}`).
- [X] Développer la validation formelle `POST /training/validate` (Couche V-Train) retournant un `ValidationReport` :
  - Layer : `"training"`.
  - Codes d'anomalies normalisés (`ValidationIssue`) :
    - `T_MODEL` (severity: `error`) : Le `model_id` n'existe pas dans le catalogue.
    - `T_PARAM` (severity: `error`) : Paramètre de type invalide ou en dehors des bornes min/max du `params_schema`.
    - `T_TASK` (severity: `error`) : Algorithme incompatible avec la tâche demandée.
    - `T_METRIC` (severity: `error`) : Métrique principale invalide pour la tâche (ex: `rmse` pour une classification).
    - `T_BUDGET` (severity: `error`) : Budget de tuning supérieur aux plafonds de `/training/resources` (Règle V10).
    - `T_GATE_DL` (severity: `error`) : Modèle Deep Learning sélectionné alors que la porte G-DL est fermée.

### Livrables

- Endpoints `/models/catalog`, `/training/resources` et `/training/validate` pleinement conformes.
- Gestionnaires d'erreurs standardisés (`ApiError` HTTP 400, 422).

**Critère de validation :** Les assertions du test `test_e2_training_service` dans `tests/test_microservices.py` passent pour le catalogue, les ressources et les modalités.

---

## Phase 3 — Moteur d'entraînement tabulaire et protocole scellé

**Objectif :** Implémenter l'exécution effective de l'entraînement des modèles de Machine Learning sur des données réelles avec calcul rigoureux et scellé du `protocol_hash` et du `config_hash`.

### Tâches

- [X] Développer le module d'ingestion et d'adaptation des données (`app/engine/trainer.py`) :
  - Support des partitions de données et isolation stricte du test set (scellé pour l'évaluation finale).
- [X] Développer l'adaptateur unifié d'entraînement (`app/engine/trainer.py`) :
  - Algorithmes supportés : `logistic_regression`, `random_forest`, `gradient_boosting`, `knn`, `linear_regression`, `ridge`.
  - Intégration de `xgboost` et `lightgbm` avec repli gracieux automatique.
  - Initialisation avec graine pseudo-aléatoire reproductible (`seed=42`).
- [X] Calculer les métriques standardisées (`app/engine/metrics.py`) :
  - **Classification :** `accuracy`, `precision`, `recall`, `f1`, `roc_auc`.
  - **Régression :** `rmse`, `mae`, `r2`, `mse`.
- [X] Calculer les empreintes cryptographiques déterministes SHA-256 (`app/engine/hashes.py`) :
  - **`config_hash`** : `SHA-256({model_id, params, seed})`.
  - **`protocol_hash`** : `SHA-256({split_id, preprocess_spec_id, primary_metric, target})`.
  - Stocker ces empreintes dans chaque enregistrement `ExperimentRun`.
- [X] Développer l'endpoint d'exécution d'entraînement `POST /training/jobs` :
  - Met à jour l'état du job dans PostgreSQL (`queued` $\rightarrow$ `running` $\rightarrow$ `succeeded` / `failed`).
  - Sérialise et sauvegarde le modèle binaire sur disque (`.joblib`) avec calcul de `checksum` SHA-256.

### Livrables

- `app/engine/trainer.py` et `app/engine/metrics.py`.
- Calcul déterministe des hashs canoniques.
- Enregistrement complet des runs réels dans `experiment_runs`.

**Critère de validation :** Un entraînement réel d'un Random Forest produit un `ExperimentRun` complet avec un `protocol_hash` reproductible et des métriques mathématiquement valides.

---

## Phase 4 — Recherche bayésienne d'hyperparamètres (Moteur HPO Optuna)

**Objectif :** Automatiser l'optimisation des hyperparamètres par recherche bayésienne sous contrainte stricte de temps et de ressources, avec traçabilité complète des essais.

### Tâches

- [X] Intégrer **Optuna** (`app/engine/hpo.py`) :
  - Échantillonner les hyperparamètres conformément aux schémas du catalogue (`params_schema`).
  - Fonction objectif évaluant le modèle sur le jeu de validation selon la `primary_metric`.
- [X] Configurer les stratégies d'optimisation avancées :
  - Échantillonneur : **TPESampler** (Tree-structured Parzen Estimator) avec graine déterministe.
  - Élagage précoce (*Early Pruning*) : **MedianPruner** pour éliminer rapidement les essais non compétitifs.
- [X] Respecter les critères d'arrêt et de budget :
  - Arrêt par nombre maximal d'essais (`budget.trials` <= cap de ressources).
  - Arrêt par délai strict d'expiration (`budget.max_minutes`).
- [X] Sauvegarder chaque essai (*trial*) en base de données :
  - Table `study_trials` : numéro `n`, score `value`, paramètres testés `params`, état `state`.
- [X] Développer la route `GET /tuning/studies/{id}` et `POST /tuning/studies` :
  - Exécution complète d'une étude Optuna, enregistrement du meilleur run en base, et retour de la trajectoire de convergence avec le `best_trial`.

### Livrables

- `app/engine/hpo.py` intégrant Optuna.
- `GET /tuning/studies/{id}` retournant la trajectoire de convergence et le meilleur essai.

**Critère de validation :** `GET /tuning/studies/study_01` retourne `best_trial.value` cohérent et l'API répond 404 `NOT_FOUND` sur une étude inexistante.

---

## Phase 5 — Traçabilité MLflow et comparaison objective (Leaderboard)

**Objectif :** Enregistrer les artefacts dans MLflow et fournir un classement impartial vérifiant rigoureusement l'intégrité du protocole (Règle V6 de `packages/contracts/validation.json`).

### Tâches

- [X] Intégrer le client **MLflow Tracking** (`app/tracking/mlflow_client.py`) :
  - Connexion au serveur MLflow (`MLFLOW_TRACKING_URI=http://mlflow:5000` ou SQLite persistant).
  - Enregistrement des paramètres, métriques et artefacts (modèle sérialisé) vers MinIO/S3 ou stockage local.
  - Attribution de l'identifiant `mlflow_run_id` au run.
- [X] Développer les routes de consultation d'expériences :
  - `GET /experiments` avec filtres combinables : `project_id`, `model_id`, `execution_id`.
  - `GET /experiments/{id}` avec détails complets (courbes d'apprentissage, artefacts, métriques).
- [X] Développer la route d'arbitrage `POST /experiments/compare` :
  - Vérifier que `run_ids` contient au moins un run (lever 400 si vide).
  - Vérifier que tous les runs existent (lever 404 si l'un d'eux est manquant).
  - **Règle V6 - Contrôle strict du protocole :**
    - Si `len({r.protocol_hash for r in runs}) > 1`, lever une erreur HTTP **`422 PROTOCOL_MISMATCH`** avec la liste détaillée des protocoles divergents.
  - Déterminer la polarité de tri selon `primary_metric` :
    - `minimize` pour `loss`, `log_loss`, `rmse`, `mae`, `mse`.
    - `maximize` pour `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `r2`.
  - Générer le `Leaderboard` ordonné avec attribution des rangs (Rank 1, 2, ...).

### Livrables

- `app/tracking/mlflow_client.py`.
- Endpoints `/experiments`, `/experiments/{id}` et `/experiments/compare` opérationnels.

**Critère de validation :** Les tests de comparaison d'`assert_api_error` (codes 400, 404, 422) dans `test_microservices.py` passent sans aucune régression.

---

## Phase 6 — Registre de modèles et gestion du cycle de vie (Model Registry)

**Objectif :** Gérer les versions immuables des modèles validés, préparer les promotions de staging/production et sérialiser les artefacts en format autonome.

### Tâches

- [X] Développer le service de registre (`app/registry/service.py`) :
  - Enregistrement d'un modèle issu d'un run validé : attribution d'un `model_version_id` (ex: `mv_xgb_prod`).
  - Stockage des métadonnées du modèle : `input_schema` (liste des `DatasetColumn` avec `name`, `dtype`, `nullable`), `environment` (versions des bibliothèques), `checksum` SHA-256 du fichier de poids.
  - Attribution des alias : `candidate`, `staging`, `production`.
  - Liaison avec le workflow d'origine : conservation de `workflow_version_id` pour la traçabilité de promotion (écart de contrat #9 résolu).
- [X] Sauvegarder l'artefact de modèle sérialisé :
  - Format Scikit-Learn / Joblib (`.joblib` / `.pkl`).
  - Format d'exportation standardisé **ONNX** / TorchScript pour inférence ultra-rapide et interopérable.
- [X] Développer les routes API du registre :
  - `GET /models/registry` filtré par `project_id`.
  - `GET /models/registry/{id}` retournant l'objet détaillé `ModelDetail` incluant le run parent complet (`ExperimentRun`).

### Livrables

- `app/registry/service.py` et routes associées.
- Sérialisation et chargement effectif des fichiers modèles.

**Critère de validation :** `GET /models/registry/{id}` retourne la spécification complète du modèle avec son run associé, et 404 sur un identifiant inconnu.

---

## Phase 7 — Moteur d'inférence en temps réel et par lot (`/inference/predict`)

**Objectif :** Remplacer l'heuristique statique actuelle par un moteur d'inférence réel capable de charger les modèles du registre et de délivrer des prédictions validées avec scores de probabilité.

### Tâches

- [X] Implémenter le moteur d'inférence réel (`app/inference/engine.py`) :
  - Chargement dynamique du modèle enregistré à partir de `model_version_id`.
  - Cache en mémoire (LRU) des modèles actifs pour éliminer les I/O disques répétitifs.
- [X] Valider et aligner les données d'entrée :
  - Support des requêtes unitaires et par lot (`records: List[Dict[str, Any]]`).
  - Vérification de la présence des colonnes requises selon le `input_schema` du modèle.
  - Détection des colonnes manquantes, valeurs nulles ou types incohérents et génération de `schema_warnings`.
- [X] Produire la réponse standardisée conforme au contrat d'interface :
  - `predictions` : Classes prédites (classification) ou valeurs numériques continues (régression).
  - `probabilities` : Matrice de probabilités calibrées pour chaque classe (ex: `[[0.85, 0.15]]`).
  - `classes` : Liste des noms de classes ordonnées (ex: `["No", "Yes"]`).
  - `schema_warnings` : Liste d'avertissements explicatifs sans échec bloquant.
- [X] Gérer le cas de repli gracieux en cas de payload vide.

### Livrables

- `app/inference/engine.py` optimisé.
- Route `POST /inference/predict` conforme aux contrats TypeScript du frontend.

**Critère de validation :** `test_microservices.py` valide `POST /inference/predict` avec code HTTP 200, retournant 1 prédiction avec classes et probabilités associées.

---

## Phase 8 — Handlers des nœuds DAG E4 & Gouvernance de plateforme

**Objectif :** Assurer l'exécution des 5 types de nœuds assignés à E2 par l'orchestrateur de workflow E4, tout en respectant la matrice de politique de gouvernance.

### Matrice d'assignation des nœuds E2

| Type de nœud | Propriétaire | Classe d'opération | Description & Rôle E2 |
|:---|:---:|:---:|:---|
| **`train.model`** | **E2** | **L2** (Calcul) | Entraînement supervisé direct d'un algorithme du catalogue. |
| **`train.tune`** | **E2** | **L2** (Calcul) | Optimisation d'hyperparamètres via étude Optuna multi-essais. |
| **`eval.compare`** | **E2** | **L0** (Consultation) | Comparaison des runs générés et compilation du leaderboard. |
| **`eval.final_test`** | **E2** | **L3** (Sensible) | Évaluation sans compromis sur le jeu de test scellé (requiert approbation L3). |
| **`model.register`** | **E2** | **L2** (Enregistrement) | Enregistrement de l'artefact produit dans le registre officiel. |

### Tâches

- [X] Développer les points d'entrée internes appelés par E4 lors de l'exécution du DAG :
  - `POST /internal/nodes/train-model` : Exécute le nœud `train.model`.
  - `POST /internal/nodes/train-tune` : Exécute le nœud `train.tune`.
  - `POST /internal/nodes/eval-compare` : Exécute le nœud `eval.compare`.
  - `POST /internal/nodes/eval-final-test` : Évalue le modèle sur le test set scellé, met à jour `test_evaluated=True` et enrichit le run avec `test_metrics`.
  - `POST /internal/nodes/model-register` : Enregistre le run sélectionné dans `model_registry`.
- [X] Sécuriser les flux inter-services :
  - Vérification du jeton de service interne ou clé partagée entre E4 et E2.
  - Respect de la règle de sécurité : E2 n'exécute pas de calcul lourd sur simple clic utilisateur direct non autorisé.
- [X] Fournir les interfaces en lecture seule pour l'assistant **E3** :
  - Permettre à E3 d'interroger `/models/catalog` pour recommander des algorithmes dans son `PlanProposal`.
  - Permettre à E3 d'interroger `/experiments/{id}` pour vulgariser les performances des runs à l'utilisateur.

### Livrables

- Dispatchers internes E2 connectés aux workers d'exécution.
- Mise à jour en temps réel de la progression du job (`progress` de 0.0 à 1.0) pour affichage SSE sur le canvas E4.

**Critère de validation :** L'orchestrateur E4 exécute avec succès un DAG contenant `data.split` $\rightarrow$ `train.model` $\rightarrow$ `eval.compare` $\rightarrow$ `eval.final_test` $\rightarrow$ `model.register`.

---

## Phase 9 — Extension Deep Learning & Intégration des paradigmes AutoML

**Objectif :** Étendre le catalogue aux architectures Deep Learning tabulaires et valoriser la recherche comparative issue du sous-projet `automl_projects`.

### Tâches

- [X] Piloter l'activation de la porte Deep Learning (**`GATE_DL_OPEN`**) :
  - Implémenter un modèle de réseau de neurones tabulaire (MLP PyTorch).
  - Conditionner la disponibilité du modèle `mlp` dans `/models/catalog` à la variable `GATE_DL_OPEN=true`.
- [X] Capitaliser sur le sous-projet de recherche **`automl_projects`** :
  - S'appuyer sur les résultats de `automl_projects/MASTER_AUTOML_MANUAL.md` pour documenter les choix d'architectures.
  - Intégrer l'exportation haute performance **MOJO / ONNX** pour une inférence sub-milliseconde.
  - Comparer les performances d'Optuna avec les stratégies de budget search frugales (FLAML / BlendSearch).
- [X] Prévoir l'intégration de **TabPFN** (modèle de fondation tabulaire en inférence directe sans entraînement itératif) pour les petits jeux de données (< 1000 lignes).

### Livrables

- Module optionnel `app/engine/dl_models.py`.
- Documentation de synthèse sur l'apport des différents paradigmes AutoML intégrés.

**Critère de validation :** Activation propre via variable d'environnement sans régression sur les modèles tabulaires classiques.

---

## Phase 10 — Qualité logicielle, tests d'intégration et soutenance

**Objectif :** Garantir la robustesse, la conformité aux contrats TypeScript du frontend et l'excellence académique des livrables pour la soutenance.

### Tâches

- [X] Exécuter et valider la suite de tests automatisés pytest (`tests/test_microservices.py` - section E2) :
  - `GET /health/live` et `GET /health/ready` (statut service et base de données connectée).
  - `GET /models/catalog` (filtrage par tâche, modalité image/interaction/audio, deep learning).
  - `GET /training/resources` (concurrence > 0 et limites de budget).
  - `GET /tuning/studies/study_01` (présence du best_trial, 404 sur étude inconnue).
  - `POST /experiments/compare` (tri selon la métrique, 400 sur liste vide, 404 sur run manquant, 422 sur mismatch).
  - `POST /inference/predict` (prédictions et probabilités conformes).
  - `GET /models/registry` et `/training/jobs` (filtrage par `project_id`, 404 sur identifiants inexistants).
- [X] Mesurer et journaliser les performances :
  - Latence d'inférence en temps réel (< 20 ms).
  - Temps d'exécution des entraînements et empreinte mémoire.
- [X] Finaliser la documentation :
  - Guide d'exécution dans `services/e2-training-service/README.md`.
  - Documentation OpenAPI Swagger vérifiée sur `http://localhost:8002/docs`.
  - Rédaction de la section E2 du rapport final de projet de fin d'année.

### Livrables

- Suite de tests validée à 100% sans régression.
- Documentation Swagger interactive accessible sur `http://localhost:8002/docs`.
- Rapport académique consolidé de l'étudiant E2.

**Critère de validation :** `.venv\Scripts\python -m pytest tests/test_microservices.py -k "test_e2"` s'exécute avec succès avec 100% de réussite.

---

## Ordre de travail et dépendances

```mermaid
flowchart LR
  P1[1 Base & PostgreSQL] --> P2[2 Catalogue & Validation V-Train]
  P2 --> P3[3 Moteur Entraînement & Protocol Hash]
  P3 --> P4[4 Moteur HPO Optuna]
  P3 --> P5[5 MLflow & Leaderboard 422]
  P4 --> P5
  P5 --> P6[6 Registre Modèles & Lignée]
  P6 --> P7[7 Moteur Inférence Réel]
  P3 --> P8[8 Nœuds E4 train/eval/register]
  P7 --> P8
  P8 --> P9[9 Extension Deep Learning]
  P8 --> P10[10 Tests & Soutenance]
  P9 --> P10
```

### Jalons de validation (Gates E2)

| Jalon | Preuve indispensable | Statut | Résultat d'audit |
| :--- | :--- | :---: | :--- |
| **G1 — Persistance opérationnelle** | Tables créées dans PostgreSQL, `GET /health/ready` au vert | ✅ **Validé** | SQLAlchemy ORM, persistance complète & DB healthcheck vert |
| **G2 — Catalogue validé** | JSON Schema conforme, validation de requêtes opérationnelle | ✅ **Validé** | `/models/catalog`, validation V-Train avec codes d'erreur `T_*` |
| **G3 — Moteur d'entraînement réel** | Modèle Scikit/XGBoost entraîné, `protocol_hash` calculé | ✅ **Validé** | Moteur multi-modèles Scikit/XGB, hash SHA-256 canonique |
| **G4 — Études HPO fonctionnelles** | Convergence Optuna prouvée avec historique des essais | ✅ **Validé** | `TPESampler` + `MedianPruner`, sauvegarde des trials en base |
| **G5 — Leaderboard scellé** | Rejet strict 422 en cas de mismatch de protocole | ✅ **Validé** | `/experiments/compare`, contrôle d'intégrité anti-fuite Règle V6 |
| **G6 — Inférence en production** | `POST /inference/predict` retourne prédictions et probabilités réelles | ✅ **Validé** | Cache LRU en mémoire, latence P95 9.19ms (< 20ms contractuel) |
| **G7 — Intégration globale** | Nœuds E4 exécutés avec succès sans erreur de contrat | ✅ **Validé** | 5 handlers DAG connectés (`train`, `tune`, `eval`, `register`) |
| **G8 — Validation académique** | Tests automatisés réussis et documentation complète | ✅ **Validé** | 36/36 tests pytest (100%), ruff 0 défaut, Swagger live & rapport |

---

## Répartition indicative des efforts

| Bloc | Part approximative du travail |
| :--- | ---: |
| Base de données, schémas relationnels & persistance (Phases 1-2) | 15 % |
| Moteur d'entraînement & Empreinte scellée (`protocol_hash`) (Phase 3) | 25 % |
| Moteur HPO Optuna & Recherche d'hyperparamètres (Phase 4) | 20 % |
| MLflow, Leaderboard & Inférence prédictive (Phases 5-7) | 20 % |
| Handlers des 5 nœuds E4, Sécurité & Tests finaux (Phases 8-10) | 20 % |

---

## Critères de réussite du projet E2

1. **Réussite scientifique & algorithmique :** Évaluation sans fuite d'information (*data leakage*), respect scrupuleux du protocole scellé (`protocol_hash`), et optimisation mesurable des métriques grâce à Optuna par rapport aux modèles par défaut.
2. **Réussite technique & logicielle :** API REST FastAPI performante, code typé, persistance PostgreSQL sans données volatiles en mémoire, sérialisation d'artefacts réutilisables et inférence à faible latence.
3. **Réussite collective :** Intégration harmonieuse avec les modules partenaires (E1 pour les splits, E4 pour l'orchestration du graphe, E3 pour la vulgarisation des métriques).
