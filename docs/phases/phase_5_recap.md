# Récapitulatif Phase 5 — Traçabilité MLflow & Comparaison Objective (Leaderboard)

---

## 🎯 C'est quoi cette phase en mots très simples ?

Dans les phases précédentes, nous avons appris à entraîner des modèles de Machine Learning et à trouver leurs meilleurs réglages avec Optuna.  
Mais dans un vrai projet d'intelligence artificielle en entreprise ou en recherche, une question essentielle se pose :  
> **« Comment garder une trace écrite infalsifiable de chaque entraînement, et comment savoir quel modèle est vraiment le meilleur sans tricher ? »**

C'est exactement ce que nous avons réalisé dans cette **Phase 5** grâce à deux briques clés :
1. **MLflow Tracking** : Le « journal de bord » automatique de nos modèles.
2. **Le Leaderboard avec Règle V6** : Le classement impartial qui vérifie que tous les modèles ont été testés selon le même protocole.

---

## 🛠️ Qu'avons-nous fait étape par étape ?

### 1. Installation et configuration de MLflow
* Nous avons installé **MLflow (version 3.18)** et mis à jour le fichier `requirements.txt`.
* Nous avons configuré une base de données de traçabilité SQLite ultra-rapide (`sqlite:///./mlflow_tracking.db`).

### 2. Création du module de tracking résilient (`app/tracking/mlflow_client.py`)
Nous avons conçu un client intelligent qui enregistre pour chaque expérience :
* **Les hyperparamètres** (ex: nombre d'arbres `n_estimators`, profondeur `max_depth`).
* **Les métriques de performance** (Accuracy, F1-score, Log Loss, etc.).
* **Les étiquettes (Tags)** (`model_id`, `project_id`, `protocol_hash`).
* **L'artefact du modèle** (le fichier sauvegardé `.joblib`).
* **Mécanisme de sécurité (Fallback)** : Si le serveur de tracking avait le moindre problème de réseau, l'entraînement ne plante jamais ! Une clé locale de secours est générée automatiquement.

### 3. Connexion automatique dans l'API (`app/main.py`)
* Chaque fois qu'un job d'entraînement (`POST /training/jobs`) ou une étude Optuna (`POST /tuning/studies`) se termine, le service appelle automatiquement MLflow.
* L'identifiant officiel `mlflow_run_id` est stocké dans la table `experiment_runs` de la base de données.
* L'état de MLflow est surveillé en temps réel dans `/health/ready`.

### 4. Le Leaderboard et la Règle V6 (`POST /experiments/compare`)
Pour classer les modèles, notre endpoint effectue un contrôle d'intégrité strict :
* **Contrôle du protocole (`protocol_hash`)** : Impossible de comparer un modèle testé sur des données A avec un modèle testé sur des données B. Si les protocoles sont différents, l'API rejette immédiatement avec l'erreur `422 PROTOCOL_MISMATCH`.
* **Direction intelligente du tri** :
  * Si la métrique est une erreur (`loss`, `rmse`, `mae`), le modèle avec le plus petit chiffre gagne (`minimize`).
  * Si la métrique est un score (`accuracy`, `f1`, `roc_auc`), le modèle avec le plus grand chiffre gagne (`maximize`).
* Attribution claire des rangs (Rank 1, Rank 2, etc.).

---

## 🧪 Les tests réalisés et résultats

1. **Test unitaire MLflow & Endpoint** :
   * Création d'un job Random Forest sur des données tabulaires.
   * Vérification de la création d'un vrai identifiant `mlflow_run_id`.
   * Résultat : **Succès immédiat (Run ID généré et tracé)**.

2. **Suite de tests complète des microservices** :
   * Commande : `pytest tests/test_microservices.py tests/test_pipeline_types.py`
   * **Résultat : 32 tests sur 32 réussis à 100% (0 échec)**.

---

## 📂 Fichiers créés et modifiés

| Fichier | Rôle dans la Phase 5 |
|:---|:---|
| `app/tracking/mlflow_client.py` | Client de connexion MLflow avec gestion des logs, métriques et fallback. |
| `app/tracking/__init__.py` | Exportation propre des fonctions de tracking. |
| `app/main.py` | Connexion du tracking MLflow dans `POST /training/jobs`, `POST /tuning/studies` et `/health/ready`. |
| `requirements.txt` | Ajout officiel de `mlflow>=2.14.0`. |

---

## 🚀 Quelle est la prochaine étape (Phase 6) ?
Maintenant que nos expériences sont suivies et comparées, nous allons passer à la **Phase 6 : Le Registre de Modèles (`Model Registry`) & Cycle de vie**.  
Elle permettra de promouvoir le meilleur modèle en **Production** ou **Staging** et de préparer son exportation au format ultra-performant **ONNX**.
