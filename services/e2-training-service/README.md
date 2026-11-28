# AI Studio — Service d'Entraînement & Évaluation de Modèles (`E2 Training Service`)

Microservice backend haute performance responsable du **catalogue de modèles**, de la **validation V-Train**, de **l'entraînement d'algorithmes (Scikit-Learn, XGBoost, PyTorch)**, de **l'optimisation bayésienne d'hyperparamètres (Optuna)**, du **traçage d'expériences (MLflow)**, du **registre de modèles certifiés** et du **moteur d'inférence temps réel**.

---

## 🏛️ Architecture & Modules Internes

Le microservice est structuré selon les meilleures pratiques d'ingénierie logicielle et de séparation des responsabilités :

```text
services/e2-training-service/
├── app/
│   ├── main.py                # Application FastAPI, endpoints REST et points d'entrée Swagger
│   ├── models.py              # Modèles relationnels SQLAlchemy (PostgreSQL / SQLite)
│   ├── schemas.py             # Schémas de validation Pydantic (alignés sur packages/contracts)
│   ├── database.py            # Moteur de session DB, seeding initial et healthcheck
│   ├── contracts.py           # Adaptateur vers automl_contracts (source de vérité partagée)
│   ├── engine/
│   │   ├── trainer.py         # Moteur d'entraînement multi-algorithmes & sérialisation Joblib
│   │   ├── hpo.py             # Moteur bayésien Optuna (TPESampler, MedianPruner)
│   │   ├── metrics.py         # Calculateur de métriques standards (Classification & Régression)
│   │   ├── hashes.py          # Calculateur canonique SHA-256 (protocol_hash & config_hash)
│   │   └── dl_models.py       # Réseaux de neurones PyTorch MLP, TabPFN & export ONNX/MOJO
│   ├── tracking/
│   │   └── mlflow_client.py   # Client d'intégration MLflow Tracking avec backend persistant
│   ├── registry/
│   │   └── service.py         # Gestionnaire du Registre (versioning séquentiel & alias)
│   ├── inference/
│   │   └── engine.py          # Moteur d'inférence temps réel avec cache mémoire LRU
│   └── nodes/
│       └── handlers.py        # Handlers des 5 nœuds DAG appelés par l'orchestrateur E4
├── artifacts/                 # Répertoire local de stockage des poids de modèles (.joblib, .pt)
├── benchmark_performance.py   # Script de mesure empirique des latences d'inférence et RAM
└── README.md                  # Documentation technique complète du service
```

---

## 🚀 Fonctionnalités & Endpoints de l'API

### 1. Santé & Gouvernance Matérielle
* `GET /health/live` : Sonde de vivacité pour orchestrateurs Kubernetes ou Docker Compose.
* `GET /health/ready` : Vérifie la connectivité active à la base de données relationnelle et à MLflow.
* `GET /training/resources` : Détecte dynamiquement les CPU/GPU disponibles et applique les plafonds budgétaires.

### 2. Catalogue d'Algorithmes & Validation
* `GET /models/catalog` : Liste les modèles disponibles (filtrables par tâche `classification`/`regression` ou modalité).
* `POST /training/validate` : Valide la conformité stricte d'une demande d'entraînement (JSON Schema des hyperparamètres, compatibilité de la tâche, et état de la porte `GATE_DL_OPEN`).

### 3. Entraînement & Optimisation Bayésienne
* `POST /training/jobs` : Lance l'entraînement supervisé d'un modèle avec calcul automatique de l'empreinte scellée `protocol_hash` et journalisation MLflow.
* `POST /tuning/studies` : Lance une étude d'optimisation d'hyperparamètres **Optuna** (TPE Sampler + Median Pruner).
* `GET /tuning/studies/{id}` : Récupère l'historique complet des essais (*trials*) et le meilleur modèle.

### 4. Leaderboard Scellé & Traçabilité MLflow
* `GET /experiments` & `GET /experiments/{id}` : Consultation des runs d'expériences archivés.
* `POST /experiments/compare` : Génère le classement officiel (**Leaderboard**). **Règle V6** : Rejette avec `422 PROTOCOL_MISMATCH` toute comparaison de runs n'ayant pas le même `protocol_hash`.

### 5. Registre de Modèles & Inférence
* `POST /models/register` : Certifie un run d'entraînement et lui attribue une version séquentielle (`v1`, `v2`, ...).
* `PATCH /models/registry/{id}/alias` : Promeut un modèle en `candidate`, `staging` ou `production`.
* `POST /inference/predict` : Exécute des prédictions en temps réel ou par lot avec calcul de probabilités et avertissements non bloquants (`schema_warnings`).

### 6. Handlers DAG pour l'Orchestrateur E4
* `POST /internal/nodes/train-model` : Nœud `train.model` (L2 - Entraînement standard).
* `POST /internal/nodes/train-tune` : Nœud `train.tune` (L2 - Recherche Optuna).
* `POST /internal/nodes/eval-compare` : Nœud `eval.compare` (L0 - Consultation Leaderboard).
* `POST /internal/nodes/eval-final-test` : Nœud `eval.final_test` (L3 - Évaluation sur test set scellé).
* `POST /internal/nodes/model-register` : Nœud `model.register` (L2 - Certification dans le Registre).

---

## ⚙️ Configuration & Variables d'Environnement

| Variable | Défaut | Description |
| :--- | :--- | :--- |
| `PORT` | `8002` | Port d'écoute HTTP du microservice FastAPI |
| `DATABASE_URL` | `sqlite:///./e2_training.db` | URL de connexion (PostgreSQL en prod, SQLite en test) |
| `MLFLOW_TRACKING_URI`| `sqlite:///./mlflow_tracking.db`| Serveur ou base SQLite de stockage des runs MLflow |
| `GATE_DL_OPEN` | `false` | Verrou de gouvernance activant les modèles Deep Learning (`mlp`) |
| `ARTIFACTS_DIR` | `./artifacts` | Répertoire de stockage des modèles sérialisés (`.joblib`, `.pt`) |

---

## ⚡ Performances Empiriques Mesurées

Résultats du banc de test automatisé (`python benchmark_performance.py`) :

* **Latence d'inférence P50 (Médiane)** : **`7.24 ms`**
* **Latence d'inférence P95** : **`9.19 ms`** (Exigence contractuelle : $< 20\text{ ms}$ — **CONFORME**)
* **Latence d'inférence P99** : **`9.92 ms`**
* **Empreinte mémoire (RAM Peak)** : **`170.42 MB`**

---

## 🧪 Exécution des Tests Automatisés

Pour lancer l'intégralité de la suite de tests avec pytest :

```bash
# Vérification du typage et conformité PEP 8
python -m ruff check --select E,F,W --ignore E501 services/e2-training-service/app/

# Exécution des tests microservices et extensions E2
python -m pytest tests/test_e2_deep_learning.py tests/test_e2_dag_nodes.py tests/test_microservices.py tests/test_pipeline_types.py -v
```
