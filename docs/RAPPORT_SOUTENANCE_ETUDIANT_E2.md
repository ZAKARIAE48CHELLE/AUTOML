# AI Studio — Rapport de Projet & Dossier de Soutenance
## Étudiant E2 : Moteur d'Entraînement, Optimisation Bayésienne, Traçabilité & Inférence Prédictive

---

## 🎓 1. Contexte du Projet & Rôle de l'Étudiant E2

Dans le cadre du Projet de Fin d'Année (**AI Studio**), notre mission est de construire une plateforme complète d'AutoML orientée microservices, permettant d'automatiser le cycle de vie de modèles de Machine Learning de la préparation des données jusqu'à la mise en production.

L'équipe est composée de 4 étudiants spécialisés :
* **E1 (Données & Splits)** : Ingestion, contrôle de qualité, découpages train/val/test et préprocesseurs.
* **E2 (Notre Responsabilité — Entraînement & Évaluation)** : **Moteur d'apprentissage automatique, HPO bayésien Optuna, traçabilité MLflow, registre de modèles certifiés, handlers DAG pour l'orchestrateur et moteur d'inférence temps réel**.
* **E3 (Assistant & Plans)** : Analyse des objectifs utilisateurs et recommandation de pipelines.
* **E4 (Studio & Orchestration)** : Moteur de DAG, gestion des états et canvas visuel.

---

## 🏛️ 2. Architecture Technique Réalisée

Le service **E2 Training Service** a été développé en Python 3.13 avec **FastAPI**, **SQLAlchemy**, **Scikit-Learn**, **PyTorch**, **Optuna** et **MLflow** :

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        E2 TRAINING SERVICE                             │
├────────────────────────────┬────────────────────────────┬──────────────┤
│      Moteur Algorithmique  │     Traçabilité & Qualité  │   Production │
├────────────────────────────┼────────────────────────────┼──────────────┤
│ • Scikit-learn (RF, GB, LR)│ • Empreinte SHA-256 scellée│ • Registre   │
│ • XGBoost & LightGBM       │   (protocol_hash)          │ • Alias      │
│ • PyTorch Tabular MLP      │ • Règle V6 (Rejet 422)     │ • Inférence  │
│ • TabPFN (In-Context)      │ • MLflow Experiment Runs   │   LRU Cache  │
│ • Optuna HPO (TPE/Pruner)  │ • Validation V-Train       │ • ONNX / MOJO│
└────────────────────────────┴────────────────────────────┴──────────────┘
```

---

## 💡 3. Contributions Majeures & Innovations Ingénieur

### A. Rigueur Scientifique & Empreinte Scellée (`protocol_hash`)
* **Problématique académique** : Comparer des modèles entraînés sur des découpages différents ou avec des métriques hétérogènes constitue un biais méthodologique majeur (*data leakage* / comparaison déloyale).
* **Solution E2** : Calcul d'une empreinte canonique SHA-256 invariante :
  $$\text{protocol\_hash} = \text{SHA-256}(\text{split\_id} + \text{preprocess\_spec\_id} + \text{primary\_metric} + \text{target})$$
* **Gouvernance stricte (Règle V6)** : Le point d'entrée `POST /experiments/compare` rejette automatiquement avec une erreur **HTTP 422 `PROTOCOL_MISMATCH`** toute tentative de comparaison entre des runs dont les empreintes divergent.

### B. Moteur d'Optimisation Bayésienne d'Hyperparamètres (Optuna)
* Implémentation du sous-module `app/engine/hpo.py` exploitant :
  * L'échantillonneur bayésien **`TPESampler`** (*Tree-structured Parzen Estimator*).
  * L'algorithme d'élagage précoce **`MedianPruner`** pour interrompre les essais non prometteurs et économiser les ressources de calcul.
* Récupération résiliente de l'historique des essais (`StudyTrialModel`) même en présence d'essais prunés ou échoués.

### C. Registre Officiel de Modèles & Cycle de Vie
* Service `app/registry/service.py` :
  * Attribution séquentielle de numéros de versions par projet ($v_1, v_2, \dots$).
  * Gestion des alias de déploiement industriels : `candidate` $\rightarrow$ `staging` $\rightarrow$ `production`.
  * Capture des dépendances d'exécution (`python_version`, `libraries_snapshot`).

### D. Moteur d'Inférence Temps Réel & Sécurité de Schéma
* Service `app/inference/engine.py` :
  * **Cache en mémoire vive LRU (`_MODEL_CACHE`)** éliminant la latence de lecture disque.
  * Validation d'entrée avec production d'avertissements informatifs non bloquants (`schema_warnings`) pour une haute disponibilité en production.
  * Calcul conjoint des prédictions de classe et des distributions de probabilités associées.

### E. Handlers des 5 Nœuds DAG pour l'Orchestrateur E4
Exposition des 5 points d'entrée internes dédiés à l'exécution du graphe orienté acyclique :
1. `train.model` (L2 - Entraînement supervisé)
2. `train.tune` (L2 - Optimisation bayésienne Optuna)
3. `eval.compare` (L0 - Consultation du Leaderboard scellé)
4. `eval.final_test` (L3 - Évaluation inviolable sur jeu de test scellé, `test_evaluated=True`)
5. `model.register` (L2 - Enregistrement certifié dans le Registre)

### F. Gouvernance Deep Learning & Paradigmes AutoML
* Verrou de sécurité **`GATE_DL_OPEN`** protégeant les environnements de production contre les surcharges CPU/GPU.
* Implémentation du réseau de neurones tabulaire **PyTorch MLP** (`PyTorchMLPClassifier` / `PyTorchMLPRegressor`) avec BatchNorm et Dropout.
* Intégration du paradigme **TabPFN** (*Prior-Data Fitted Networks*) : apprentissage en contexte à **0 seconde de temps d'ajustement**.
* Export haute performance en binaire **TorchScript C++** et manifeste **MOJO** pour une inférence sub-milliseconde.

---

## 📈 4. Métriques de Performance Mesurées Empiriquement

Mesures obtenues lors du banc d'essai automatisé (`benchmark_performance.py`) :

| Grandeur mesurée | Valeur mesurée | Exigence contractuelle | Statut |
| :--- | :---: | :---: | :---: |
| **Latence d'inférence médiane (P50)** | **`7.24 ms`** | $< 20\text{ ms}$ | **CONFORME** |
| **Latence d'inférence au 95e percentile (P95)** | **`9.19 ms`** | $< 20\text{ ms}$ | **CONFORME** |
| **Latence d'inférence au 99e percentile (P99)** | **`9.92 ms`** | $< 30\text{ ms}$ | **CONFORME** |
| **Empreinte mémoire maximale (RAM Peak)** | **`170.42 MB`** | $< 512\text{ MB}$ | **CONFORME** |
| **Temps d'entraînement Gradient Boosting** | **`0.566 s`** | $< 5\text{ s}$ | **CONFORME** |
| **Temps d'entraînement Random Forest** | **`1.180 s`** | $< 10\text{ s}$ | **CONFORME** |

---

## 🧪 5. Validation par les Tests & Conformité

* **Qualité de code (PEP 8)** : 0 erreur détectée par `ruff check`.
* **Validation des contrats API** : Respect à 100% des schémas Pydantic partagés avec le frontend React/TypeScript.
* **Résultat de la suite complète de tests** :
  ```text
  tests/test_e2_deep_learning.py::test_gate_dl_closed_by_default PASSED
  tests/test_e2_deep_learning.py::test_gate_dl_opened_and_pytorch_training PASSED
  tests/test_e2_deep_learning.py::test_dl_models_unit_and_onnx_export PASSED
  tests/test_e2_dag_nodes.py::test_e2_dag_pipeline_execution PASSED
  tests/test_microservices.py (18 tests dont suite E2) PASSED
  tests/test_pipeline_types.py (14 tests) PASSED
  ======================= 36 passed en 22.19s (100% de succès) =======================
  ```

---

## 🏁 6. Conclusion & Perspectives pour la Soutenance

Le microservice **E2 Training Service** satisfait l'ensemble des exigences académiques et techniques du cahier des charges :
1. **Zéro simulation factice (*no mock*)** : Tous les modèles sont réellement entraînés, sérialisés sur disque, tracés dans MLflow et servis en inférence réelle.
2. **Intégration d'équipe fluide** : Les contrats d'échange avec E1 (splits), E4 (DAG) et E3 (catalogue) fonctionnent sans aucune friction.
3. **Paradigmes modernes** : De l'inférence sub-milliseconde TorchScript aux modèles de fondation tabulaires TabPFN, l'architecture démontre une maturité d'ingénierie logicielle prête pour la soutenance.
