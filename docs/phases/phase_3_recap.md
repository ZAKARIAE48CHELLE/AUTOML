# Phase 3 — Rapport Récapitulatif : Moteur d'Entraînement Réel & Protocole Scellé

> **Public visé :** Débutant en développement backend & Machine Learning  
> **Module :** E2 — Model Training & Evaluation  
> **Statut de la phase :** ✅ **100% Terminé et Validé**  
> **Date de réalisation :** 27 Novembre 2026  

---

## 1. Quel était le but de cette Phase 3 ?

Dans les phases précédentes, nous avions préparé la base de données et vérifié les réglages des utilisateurs. Mais les modèles ne s'entraînaient pas encore pour de vrai !

**Le but de la Phase 3 était de donner vie aux algorithmes d'IA :**
1. Prendre de véritables données chiffrées ($X$ et $y$).
2. Entraîner un vrai modèle mathématique (Scikit-Learn, XGBoost, LightGBM).
3. Calculer ses vraies notes (Accuracy, F1, ROC-AUC, RMSE).
4. Sauvegarder le modèle entraîné sous forme de fichier binaire (`.joblib`) sur le disque dur.
5. Sceller le résultat avec un code de sécurité inviolable : le **`protocol_hash`**.

---

## 2. Qu'est-ce qu'on a construit concrètement ?

Nous avons créé un tout nouveau dossier dédié au calcul intelligent : **`services/e2-training-service/app/engine/`**.

### Action 1 : La Fabrique d'Algorithmes (`app/engine/trainer.py`)
- Cette fabrique est capable d'instancier n'importe quel algorithme selon l'identifiant demandé :
  - **Classification :** `logistic_regression`, `random_forest`, `gradient_boosting`, `knn`, et nativement `xgboost` / `lightgbm` s'ils sont installés.
  - **Régression :** `linear_regression`, `ridge`, `random_forest`, `gradient_boosting`.
- Elle applique une graine aléatoire fixe (`seed=42`) pour que les calculs soient **100% reproductibles** : si vous relancez l'entraînement deux fois, vous obtiendrez exactement le même score.
- **Sérialisation :** À la fin de l'apprentissage, le modèle est sauvegardé dans le dossier `artifacts/` au format `.joblib`, et son empreinte numérique SHA-256 (`checksum`) est calculée pour prouver qu'il n'a pas été corrompu.

---

### Action 2 : La Calculatrice de Métriques (`app/engine/metrics.py`)
Au lieu d'inventer des chiffres, nous calculons les vraies formules statistiques :
- **Pour la Classification (ex: prédire si un client part ou reste) :**
  - `accuracy` : Le pourcentage global de bonnes réponses.
  - `precision` : Quand le modèle dit "Oui", a-t-il souvent raison ?
  - `recall` (Rappel) : Le modèle a-t-il réussi à attraper tous les cas positifs ?
  - `f1` : La moyenne harmonique entre précision et rappel (la métrique reine quand les données sont déséquilibrées).
  - `roc_auc` : La capacité du modèle à bien séparer les probabilités des deux classes.
- **Pour la Régression (ex: prédire un prix ou une durée) :**
  - `rmse` : L'erreur quadratique moyenne (pénalise les grosses erreurs).
  - `mae` : L'erreur absolue moyenne (en euros ou en unités directes).
  - `r2` : Le coefficient de détermination (proche de 1 = excellente prédiction).

---

### Action 3 : Les Empreintes Cryptographiques (`app/engine/hashes.py`)
Pourquoi a-t-on besoin de cryptographie en Machine Learning ?
- **Le `config_hash`** : C'est la signature exacte du modèle et de ses réglages (`model_id` + `params` + `seed`).
- **Le `protocol_hash`** : C'est le contrat de fair-play scientifique !  
  Il combine en un code SHA-256 unique : le découpage des données (`split_id`), la recette de nettoyage (`preprocess_spec_id`), et la métrique principale (`primary_metric`).  
  👉 **Règle d'or :** Deux étudiants ou deux modèles ne peuvent apparaître sur le même tableau de classement (*Leaderboard*) que s'ils partagent **exactement le même `protocol_hash`**. C'est le cœur de la règle officielle **V6** !

---

### Action 4 : L'Exécution des Jobs (`POST /training/jobs`)
Dans `app/main.py`, nous avons ouvert la route qui déclenche tout ce processus :
1. Crée un job en base de données avec le statut `running`.
2. Lance l'entraînement réel avec `train_model()`.
3. Enregistre l'expérience dans `experiment_runs` avec les vraies métriques calculées.
4. Passe le job au statut `succeeded` avec une barre de progression à `1.0` (100%).

---

## 3. Les Tests : Preuve de fonctionnement

### Test 1 : Vérification directe du moteur d'entraînement
Nous avons entraîné un Random Forest en direct avec notre moteur :
```text
Trained RF: {'accuracy': 1.0, 'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'roc_auc': 1.0}
Config Hash: sha256:72c65aaf197116a7
Protocol Hash: sha256:c72af3a8f6694b55
```
👉 Le modèle a appris, les métriques sont calculées, et les hashs sont générés !

### Test 2 : Suite complète de tests du projet
```powershell
python -m pytest tests\test_microservices.py tests\test_pipeline_types.py -v
```
```text
======================= 32 passed, 1 warning in 10.30s ========================
```
👉 **100% des 32 tests passent avec succès sans aucune régression.**

---

## 4. Petit lexique pour débutant

| Terme | Définition simple |
|:---|:---|
| **Poids / Modèle entraîné** | La mémoire acquise par l'algorithme après avoir analysé les données d'entraînement. C'est l'équivalent du "cerveau" de l'IA. |
| **Sérialisation (`.joblib`)** | L'action de congeler un objet Python complexe sous forme de fichier binaire sur le disque dur, pour pouvoir le recharger instantanément plus tard sans ré-entraîner. |
| **Overfitting (Sur-apprentissage)** | Quand un modèle apprend par cœur les données d'entraînement mais échoue sur les nouvelles données. C'est pour cela qu'on évalue toujours sur le jeu de validation `val`. |
| **`protocol_hash`** | Le cadenas scientifique qui prouve que deux modèles ont été jugés sur un pied d'égalité absolu. |

---

## 5. Et maintenant, quelle est la suite ?

Avec les Phases 1, 2 et 3 validées, notre modèle sait maintenant s'entraîner avec des réglages fixes.  
👉 Mais qui décide des meilleurs réglages ?  
C'est l'objet de la **Phase 4 : L'Optimisation Bayésienne d'Hyperparamètres avec Optuna** !  
Dans la phase suivante, l'ordinateur va chercher tout seul, de manière intelligente et guidée, les réglages qui maximisent le F1-score sans intervention humaine.
