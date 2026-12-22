# Récapitulatif Phase 8 — Handlers des 5 Nœuds DAG d'E4 & Gouvernance de Plateforme

---

## 🎯 C'est quoi cette phase en mots très simples ?

Dans notre projet de fin d'année (*AI Studio*), l'application fonctionne sous la forme de microservices collaboratifs :
* **E4 (Studio / Orchestrateur)** est le chef d'orchestre : il construit et exécute un graphe orienté (**DAG** ou *Directed Acyclic Graph*) qui représente toutes les étapes d'un projet d'IA, de la donnée brute jusqu'à la mise en production.
* **E2 (Notre service — Entraînement & Modèles)** est l'usine mathématique : c'est nous qui savons comment entraîner les algorithmes, ajuster leurs hyperparamètres, comparer leurs scores et certifier les meilleurs modèles.

> **« Un DAG, c'est comme une recette de cuisine en étapes connectées. E4 dit "Étape 3 : Entraîne le modèle", et appelle notre service E2 pour faire le travail lourd et lui rendre le résultat certifié. »**

Dans cette **Phase 8**, nous avons développé les **5 points d'entrée internes** permettant à E4 d'exécuter chaque nœud E2 du graphe de manière fiable et sécurisée.

---

## 🏗️ Les 5 Nœuds DAG développés pour E4

| Nœud DAG | Niveau de risque | Rôle & Action concrète dans E2 |
| :--- | :---: | :--- |
| **`train.model`** | **L2** (Calcul) | Entraîne un modèle du catalogue (ex: Random Forest, Régression Logistique) avec validation croisée, calcule le `protocol_hash` scellé et journalise le run dans MLflow. |
| **`train.tune`** | **L2** (Calcul) | Lance une étude bayésienne **Optuna** avec l'échantillonneur TPE et le pruner médian sur $N$ essais, puis ré-entraîne le meilleur modèle vainqueur. |
| **`eval.compare`** | **L0** (Consultation) | Compare objectivement les runs générés, vérifie la stricte concordance des protocoles d'évaluation et compile le classement officiel (**Leaderboard**). |
| **`eval.final_test`** | **L3** (Sensible) | Évalue le modèle sélectionné sur le jeu de test scellé et inviolable (*held-out test set*), active `test_evaluated=True` et enregistre les `test_metrics`. |
| **`model.register`** | **L2** (Registre) | Enregistre formellement l'artefact entraîné dans le Registre de Modèles avec un numéro de version incrémental et un alias initial (`candidate`). |

---

## 🛠️ Qu'avons-nous réalisé concrètement ?

### 1. Définition des schémas d'échange (`app/schemas.py`)
Nous avons défini les formats standards attendus par le protocole inter-services :
* **`NodeExecutionRequest`** : contient l'identifiant du nœud (`node_id`), l'identifiant du projet (`project_id`), de l'exécution (`execution_id`), les entrées des nœuds amont (`inputs`) et les paramètres d'exécution (`params`).
* **`NodeExecutionResult`** : retourne le statut standardisé (`succeeded` ou `failed`), le dictionnaire des résultats clés (`output`), ou un message clair en cas d'anomalie (`error`).

### 2. Implémentation des 5 handlers isolés (`app/nodes/handlers.py`)
Chaque handler possède sa propre responsabilité métier sans effet de bord :
* **`handle_train_model`** : Génération ou réception du split d'entraînement/validation, exécution de `train_model()`, persistance dans `ExperimentRunModel` et traçabilité dans MLflow.
* **`handle_train_tune`** : Configuration des hyperparamètres, orchestration d'Optuna via `run_optuna_study()`, persistance de l'historique des essais (`StudyTrialModel`), et sélection du meilleur modèle.
* **`handle_eval_compare`** : Récupération des runs candidats, validation du `protocol_hash`, et tri automatique (maximisation pour F1/Accuracy/ROC-AUC, minimisation pour MSE/MAE/RMSE).
* **`handle_eval_final_test`** : Scellement de l'évaluation finale pour éviter toute fuite d'information (*data leakage*), enregistrement des `test_metrics`.
* **`handle_model_register`** : Inscription officielle dans le catalogue de production via `register_model_version()`.

### 3. Exposition des routes REST internes (`app/main.py`)
Cinq endpoints FastAPI dédiés ont été ouverts :
* `POST /internal/nodes/train-model`
* `POST /internal/nodes/train-tune`
* `POST /internal/nodes/eval-compare`
* `POST /internal/nodes/eval-final-test`
* `POST /internal/nodes/model-register`

---

## 🧪 Tests & Validation Automatisée

Un test d'intégration complet de bout en bout a été conçu dans `tests/test_e2_dag_nodes.py` :
1. **Exécution de `train.model`** : Entraînement réussi d'une Forêt Aléatoire, métriques F1 enregistrées.
2. **Exécution de `train.tune`** : Recherche bayésienne Optuna sur Gradient Boosting en 3 essais, extraction du `best_run_id`.
3. **Exécution de `eval.compare`** : Classement objectif entre le Random Forest et le Gradient Boosting optimisé.
4. **Exécution de `eval.final_test`** : Validation sur le jeu de test scellé avec calcul des métriques de généralisation.
5. **Exécution de `model.register`** : Enregistrement du champion en Version 1 sous l'alias `candidate`.
6. **Inférence prédictive vérifiée** : `POST /inference/predict` a interrogé avec succès ce modèle fraîchement enregistré et retourné les prédictions et probabilités réelles.

**Résultat global des tests :**
```text
33 passed, 1 warning in 19.35s (100% de réussite)
```
Toutes les règles de linter `ruff` (conformité PEP 8, zéro import inutilisé) sont validées à 100%.

---

## 🚀 Prochaine Étape : Phase 9 & 10

* **Phase 9 — Extension Deep Learning & Paradigmes AutoML** :
  * Intégration de la porte d'activation Deep Learning (`GATE_DL_OPEN`).
  * Intégration de l'architecture **MLP PyTorch** tabulaire.
  * Prise en compte de **TabPFN** (modèle de fondation tabulaire) pour les jeux de données restreints.
* **Phase 10 — Qualité finale & Soutenance académique**.
