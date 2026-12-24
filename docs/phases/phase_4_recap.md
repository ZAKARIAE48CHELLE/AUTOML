# Phase 4 — Rapport Récapitulatif : Moteur HPO & Optimisation Bayésienne avec Optuna

> **Public visé :** Débutant en développement backend & Machine Learning  
> **Module :** E2 — Model Training & Evaluation  
> **Statut de la phase :** ✅ **100% Terminé et Validé**  
> **Date de réalisation :** 27 Novembre 2026  

---

## 1. Quel était le but de cette Phase 4 ?

Dans la Phase 3, nous avons appris à entraîner un modèle avec des réglages choisis à la main (ex: 100 arbres).  
Mais comment savoir si **100 arbres** est vraiment le meilleur choix ? Pourquoi pas 150 ? Quel taux d'apprentissage (`learning_rate`) choisir ?

Deux méthodes traditionnelles existent mais sont mauvaises :
- **Grid Search (Recherche par grille) :** Tester toutes les combinaisons possibles. C'est beaucoup trop lent et peut prendre des jours.
- **Random Search (Recherche au hasard) :** Tester au hasard. C'est imprécis et gaspille du temps sur des réglages absurdes.

👉 **La solution moderne (étudiée dans vos rapports de recherche) : L'Optimisation Bayésienne avec Optuna.**  
Optuna agit comme un joueur d'échecs : à chaque essai (*trial*), il analyse les résultats précédents pour deviner où se trouvent les meilleurs réglages, et il arrête immédiatement les essais qui commencent mal !

---

## 2. Qu'est-ce qu'on a construit concrètement ?

### Action 1 : Installation & Intégration d'Optuna
- Nous avons installé la bibliothèque officielle **`optuna` (version 5.1.0)** dans l'environnement Python et l'avons ajoutée à `requirements.txt`.

---

### Action 2 : Le Moteur HPO Intelligent (`app/engine/hpo.py`)
Nous avons développé le chef d'orchestre de l'optimisation automatique :

1. **Échantillonnage dynamique (`sample_parameters_from_schema`)** :
   - Au lieu de coder en dur les paramètres, le moteur lit le fichier `models.json`.
   - Si un paramètre est un entier (ex: `n_estimators` entre 10 et 500), Optuna choisit un entier.
   - Si c'est un flottant (ex: `learning_rate` entre 0.001 et 0.5), Optuna utilise une échelle logarithmique intelligente.
2. **L'échantillonneur bayésien (`TPESampler`)** :
   - C'est l'algorithme *Tree-structured Parzen Estimator*. Il apprend des essais réussis pour guider les prochains essais vers le sommet de la colline de performance.
3. **L'élagueur précoce (`MedianPruner`)** :
   - Imaginez qu'au bout de 2 étapes, un modèle ait un score catastrophique de 20%. Pourquoi perdre 5 minutes à finir son entraînement ?
   - Le `MedianPruner` coupe net l'essai (statut `PRUNED`) et passe immédiatement au suivant !

---

### Action 3 : Sauvegarde en Base & Endpoint d'Étude (`POST /tuning/studies`)
Nous avons connecté Optuna à votre base de données PostgreSQL :
1. Une étude est créée avec son identifiant (ex: `study_01`).
2. Chaque essai est sauvegardé dans la table `study_trials` avec son numéro (`n`), sa note (`value`), ses réglages testés (`params`) et son statut (`COMPLETE` ou `PRUNED`).
3. Dès que l'étude est finie, le moteur prend les **meilleurs hyperparamètres découverts (`best_params`)**, entraîne le modèle champion final, et le sauvegarde en artefact `.joblib`.
4. L'endpoint `GET /tuning/studies/{id}` permet au frontend d'afficher la courbe de progression et le meilleur résultat (`best_trial`).

---

## 3. Les Tests : Preuve de fonctionnement

### Test 1 : Vérification directe de l'optimisation bayésienne
Nous avons lancé une étude automatique de 5 essais sur un Random Forest :
```text
Optuna Best Params: {'n_estimators': 25, 'max_depth': 8}
Optuna Best Value: 1.0
Num Trials: 5
```
👉 En seulement 5 essais, Optuna a automatiquement exploré l'espace des paramètres et trouvé la combinaison gagnante pour obtenir un score parfait de 1.0 !

### Test 2 : Suite complète de tests du projet
```powershell
python -m pytest tests\test_microservices.py tests\test_pipeline_types.py -v
```
```text
======================= 32 passed, 1 warning in 11.01s ========================
```
👉 **32 tests sur 32 réussis sans aucune erreur (100% de succès) !**

---

## 4. Petit lexique pour débutant

| Terme | Définition simple |
|:---|:---|
| **HPO (Hyperparameter Optimization)** | L'automatisation de la recherche des meilleurs réglages d'un modèle d'IA. |
| **Trial (Essai)** | Une tentative d'entraînement avec un jeu de réglages précis (ex: Essai 1 avec 20 arbres, Essai 2 avec 80 arbres). |
| **TPE Sampler** | L'algorithme mathématique intelligent qui choisit le prochain réglage à tester en apprenant des erreurs passées. |
| **Pruning (Élagage)** | L'interruption immédiate d'un entraînement qui s'annonce mauvais, pour économiser du temps et de l'énergie. |
| **Best Trial** | L'essai champion qui a obtenu le score le plus élevé de toute l'étude. |

---

## 5. Et maintenant, quelle est la suite ?

Maintenant que nous savons entraîner des modèles classiques (Phase 3) et trouver automatiquement leurs meilleurs réglages (Phase 4) :
👉 Comment les comparer de manière équitable et scientifique ?  
C'est l'objet de la **Phase 5 : Traçabilité MLflow & Leaderboard d'Arbitrage Objectif** !  
Dans la phase suivante, nous allons intégrer MLflow pour tracer l'historique complet et construire l'endpoint de comparaison qui classe les modèles du premier au dernier, tout en rejetant immédiatement toute tentative de tricherie ou de comparaison déloyale (erreur 422 `PROTOCOL_MISMATCH`).
