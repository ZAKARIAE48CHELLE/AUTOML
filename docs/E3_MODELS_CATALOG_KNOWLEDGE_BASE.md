# Base de Connaissances des Modèles pour l'Agent IA (E3)
## Spécification Sémantique & Matrice de Décision — Catalogue E2 $\rightarrow$ E3 Agentic AI

> **Destinataire :** Étudiant 3 (Agentic AI & Orchestration LLM)  
> **Source de Vérité :** `packages/contracts/models.json` & Microservice `services/e2-training-service`  
> **Version :** 2.1.0 · Novembre 2026 · Projet de Fin d'Études EMSI 5IASD  
> **Objectif :** Fournir à l'Agent conversationnel E3 l'ensemble des règles de décision, profils de données idéaux, forces, faiblesses, coûts et contraintes pour formuler des propositions de workflows pertinentes (`PlanProposal`) et expliquer les résultats aux utilisateurs.

---

## 🏛️ 1. Rôle d'E3 et Principes de Gouvernance

L'Agent E3 ne calcule aucun modèle lui-même. Il agit comme un **Data Scientist Conseil** :
1. **L'IA propose, l'Humain approuve, E4 exécute, E2 entraîne**.
2. E3 interroge `GET /models/catalog` pour connaître les modèles actifs et `GET /training/resources` pour connaître les quotas (CPU, RAM, temps max).
3. E3 analyse le `DataProfile` (produit par E1) pour recommander l'algorithme le plus adapté.
4. E3 formule un `PlanProposal` contenant les nœuds E4 (`train.model`, `train.tune`, `eval.compare`).

---

## 🧠 2. Matrice Décisionnelle pour l'Agent IA (Decision Tree)

Lorsque l'utilisateur demande : *"Quel modèle me conseilles-tu ?"* ou *"Entraîne le meilleur modèle"*, l'Agent E3 doit appliquer l'arbre de décision suivant :

```mermaid
flowchart TD
    Start["Entrée : Profil E1 (DataProfile) + Ressources E2"] --> TaskCheck{"Type de Tâche ?"}
    
    TaskCheck -->|Classification Binaire/Multi| ClfTree{"Taille du Dataset (N lignes)"}
    TaskCheck -->|Régression Continue| RegTree{"Taille du Dataset (N lignes)"}
    TaskCheck -->|Clustering / Anomalies| UnsupTree["kmeans, isolation_forest, dbscan"]

    ClfTree -->|N < 2 000 (Petit)| P1["1. Priorité Interprétabilité : logistic_regression<br>2. Priorité Performance : random_forest ou tabpfn<br>3. Attention au surapprentissage"]
    ClfTree -->|2 000 <= N <= 50 000 (Moyen)| P2["1. Modèle équilibré : random_forest<br>2. Haute performance : xgboost ou lightgbm<br>3. Données très catégorielles : catboost"]
    ClfTree -->|N > 50 000 (Grand / Big Data)| P3["1. Vitesse d'entraînement : lightgbm (ultra-rapide)<br>2. Performance brute : xgboost avec HPO Optuna<br>3. Ensembles multi-couches : autogluon_tabular"]

    RegTree -->|N < 2 000| R1["1. Linéaire simple : linear_regression ou ridge (L2)<br>2. Non-linéaire robuste : random_forest"]
    RegTree -->|N >= 2 000| R2["1. Défaut : gradient_boosting ou lightgbm<br>2. Tuning poussé : xgboost avec Optuna (train.tune)"]

    P1 & P2 & P3 & R1 & R2 --> GateCheck{"Barrière Deep Learning (G-DL) ?"}
    GateCheck -->|Porte Fermée| NoDL["Exclure mlp et tabnet des propositions"]
    GateCheck -->|Porte Ouverte| AllowDL["Proposer mlp ou tabnet si relations hautement non-linéaires"]
```

---

## 📋 3. Fiches Détaillées des Modèles Tabulaires (Périmètre E2)

### A. Famille Linéaire & Baselines

#### 1. `logistic_regression` — Régression Logistique
* **Identifiant technique :** `logistic_regression`
* **Famille :** Linéaire | **Modalité :** `tabular` | **Tâches :** `classification`
* **Interprétabilité :** ⭐⭐⭐⭐⭐ (Excellente — Coefficients $w_i$ et Odd-Ratios directement explicables)
* **Déterminisme :** `exact` (`seed: 42`)
* **Prérequis d'installation :** `scikit-learn==1.5.2` (inclus d'office)
* **Quand l'Agent E3 doit le proposer :**
  * Dataset de petite à moyenne taille ($N < 5\,000$).
  * Secteurs réglementés exigeant une justification stricte de chaque prédiction (banque, crédit, santé).
  * Séparabilité quasi-linéaire ou grand nombre de variables creuses (*sparse*).
* **Quand l'Agent E3 doit l'éviter :**
  * Relations fortement non-linéaires ou interactions complexes entre features non prétraitées.
* **Hyperparamètres clés à ajuster (HPO) :**
  * `C` (régularisation inverse) : intervalle $[0.001, 100.0]$ (défaut : `1.0`).
  * `penalty` : `'l2'` (standard) ou `'l1'` (sélection de variables).

---

#### 2. `linear_regression` & `ridge` — Régression Linéaire & Ridge
* **Identifiants techniques :** `linear_regression` / `ridge`
* **Famille :** Linéaire | **Modalité :** `tabular` | **Tâches :** `regression`
* **Interprétabilité :** ⭐⭐⭐⭐⭐ (Totale)
* **Déterminisme :** `exact`
* **Prérequis d'installation :** `scikit-learn==1.5.2` (inclus d'office)
* **Quand l'Agent E3 doit le proposer :**
  * Variable cible continue avec relation proportionnelle aux entrées.
  * `ridge` est fortement recommandé si le profil E1 détecte de la colinéarité entre colonnes ($R^2 > 0.85$).
* **Hyperparamètres clés :**
  * Pour `ridge` : `alpha` $\in [0.01, 1000.0]$ (force de la pénalité $L_2$).

---

### B. Famille des Arbres & Forêts Aléatoires

#### 3. `random_forest` — Forêt Aléatoire (Random Forest)
* **Identifiant technique :** `random_forest`
* **Famille :** Arbres | **Modalité :** `tabular` | **Tâches :** `classification`, `regression`
* **Interprétabilité :** ⭐⭐⭐ (Moyenne — Feature Importance globale, boîtes grises)
* **Déterminisme :** `exact` (`seed: 42`)
* **Prérequis d'installation :** `scikit-learn==1.5.2` (inclus d'office)
* **Forces majeures :**
  * Quasi insensible aux valeurs aberrantes (*outliers*).
  * Ne nécessite pas de normalisation préalable des données (les arbres se basent sur des seuils).
  * Très peu de risque d'overfitting grâce au bagging (bootstrap + sélection aléatoire de sous-ensembles de features).
* **Quand l'Agent E3 doit le proposer :**
  * Comme premier modèle de référence non-linéaire (*baseline robuste*).
  * Datasets de taille petite à moyenne ($1\,000 \le N \le 30\,000$).
* **Hyperparamètres clés :**
  * `n_estimators` : $[50, 500]$ (défaut : `100`).
  * `max_depth` : $[3, 25]$ (défaut : `None` ou `10` pour éviter de trop gros arbres).
  * `min_samples_split` : $[2, 10]$.

---

### C. Famille Boosting (Haute Performance Tabulaire)

#### 4. `gradient_boosting` — Gradient Boosting Standard (scikit-learn)
* **Identifiant technique :** `gradient_boosting`
* **Famille :** Boosting | **Modalité :** `tabular` | **Tâches :** `classification`, `regression`
* **Interprétabilité :** ⭐⭐ (Faible — Ensembles séquentiels d'arbres résiduels)
* **Déterminisme :** `tolerance`
* **Prérequis d'installation :** `scikit-learn==1.5.2` (100% garanti sans dépendance C++)
* **Rôle pour E3 :**
  * Le modèle de Boosting de référence universel. Il fonctionne partout même sur un serveur restreint sans compilateur externe.
* **Hyperparamètres clés :**
  * `n_estimators` : $[50, 300]$ (défaut : `200`).
  * `learning_rate` : $[0.01, 0.3]$ (défaut : `0.1`).
  * `max_depth` : $[2, 6]$ (défaut : `3`).

---

#### 5. `xgboost` — eXtreme Gradient Boosting
* **Identifiant technique :** `xgboost`
* **Famille :** Boosting | **Modalité :** `tabular` | **Tâches :** `classification`, `regression`
* **Interprétabilité :** ⭐⭐ (Importance des variables par Gain / Weight / Cover)
* **Déterminisme :** `exact`
* **Prérequis d'installation :** `xgboost>=2.0.0 (fallback scikit-learn)`
* **Quand l'Agent E3 doit le proposer :**
  * Compétitions de Machine Learning, recherche du score maximal de précision / AUC / F1.
  * Données hétérogènes avec valeurs manquantes (XGBoost gère nativement la direction par défaut des branches).
* **Hyperparamètres clés pour le tuning Optuna :**
  * `n_estimators` : $[50, 1000]$ (défaut : `100`).
  * `learning_rate` : $[0.01, 0.2]$ (défaut : `0.1`).
  * `max_depth` : $[3, 10]$ (défaut : `6`).
  * `subsample` : $[0.6, 1.0]$.

---

#### 6. `lightgbm` — Light Gradient Boosting Machine (Microsoft)
* **Identifiant technique :** `lightgbm`
* **Famille :** Boosting | **Modalité :** `tabular` | **Tâches :** `classification`, `regression`
* **Interprétabilité :** ⭐⭐
* **Déterminisme :** `exact`
* **Prérequis d'installation :** `lightgbm>=4.5.0 (fallback scikit-learn)`
* **Points forts uniques à mentionner par E3 :**
  * **Vitesse extrême** : Entraînement 5x à 10x plus rapide que XGBoost grâce à la croissance des arbres par feuille (*Leaf-wise*) et l'échantillonnage GOSS (*Gradient-based One-Side Sampling*).
  * Consommation de mémoire RAM divisée par 2.
* **Quand l'Agent E3 doit le proposer :**
  * Dès que le dataset dépasse $20\,000$ lignes ou que l'utilisateur a un quota de temps court dans `GET /training/resources`.
* **Hyperparamètres clés :**
  * `num_leaves` : $[15, 127]$ (défaut : `31`).
  * `learning_rate` : $[0.01, 0.15]$.
  * `n_estimators` : $[100, 1500]$.

---

#### 7. `catboost` — Categorical Boosting (Yandex)
* **Identifiant technique :** `catboost`
* **Famille :** Boosting | **Modalité :** `tabular` | **Tâches :** `classification`, `regression`
* **Interprétabilité :** ⭐⭐
* **Déterminisme :** `exact`
* **Prérequis d'installation :** `catboost>=1.2.0 (fallback scikit-learn)`
* **Points forts uniques à mentionner par E3 :**
  * Traitement automatique et optimal des variables catégorielles sans explosion de dimensions (*Target Encoding* ordonné en ligne).
  * Moins sensible au réglage fin des hyperparamètres par rapport à XGBoost.
* **Quand l'Agent E3 doit le proposer :**
  * Dès que le `DataProfile` d'E1 signale plusieurs colonnes de type `string` ou `categorical` avec une cardinalité moyenne à élevée.
* **Hyperparamètres clés :**
  * `iterations` : $[100, 1000]$ (défaut : `100`).
  * `depth` : $[4, 10]$ (défaut : `6`).
  * `learning_rate` : $[0.01, 0.1]$.

---

### D. Famille Deep Learning Tabulaire & Modèles de Fondation

#### 8. `mlp` — Perceptron Multicouche Tabulaire (PyTorch)
* **Identifiant technique :** `mlp`
* **Famille :** Deep learning | **Modalité :** `tabular` | **Tâches :** `classification`, `regression`
* **Interprétabilité :** ⭐ (Boîte noire totale)
* **Déterminisme :** `tolerance` (reproductibilité avec `torch.manual_seed(42)`)
* **Prérequis d'installation :** `torch>=2.4.0`
* **Condition de sécurité stricte :** 
  * ⚠️ **Verrouillé par la barrière G-DL** : E3 ne peut le proposer que si `GATE_DL_OPEN = true`.
* **Quand l'Agent E3 doit le proposer :**
  * Interactions d'ordre supérieur très non-linéaires entre colonnes numériques normalisées.
  * Inférence ultra-rapide requise via compilation TorchScript / C++ MOJO.
* **Hyperparamètres clés :**
  * `hidden_layers` : `'128,64'` ou `'256,128,64'`.
  * `lr` (learning rate AdamW) : $[0.0001, 0.01]$.
  * `dropout` : $[0.0, 0.5]$ (défaut : `0.1`).
  * `epochs` : $[10, 100]$ (défaut : `30`).

---

#### 9. `tabnet` — Attention Séquentielle Tabulaire (Google Research)
* **Identifiant technique :** `tabnet`
* **Famille :** Deep learning | **Modalité :** `tabular` | **Tâches :** `classification`, `regression`
* **Interprétabilité :** ⭐⭐⭐ (Attentions masquées permettant d'observer quelles variables sont inspectées à chaque étape séquentielle)
* **Prérequis d'installation :** `pytorch-tabnet>=4.1.0, torch>=2.4.0 (porte G-DL)`
* **Quand l'Agent E3 doit le proposer :**
  * L'utilisateur veut du Deep Learning tout en conservant une traçabilité explicable de l'importance des variables étape par étape (*SparseMax Attention masks*).
* **Hyperparamètres clés :**
  * `n_d` / `n_a` : $[8, 64]$ (dimension prédictive et attentionnelle).
  * `n_steps` : $[3, 7]$ (nombre de pas d'attention séquentielle).

---

#### 10. `autogluon_tabular` — Stacking Multi-Couches AutoML
* **Identifiant technique :** `autogluon_tabular`
* **Famille :** Ensemble | **Modalité :** `tabular` | **Tâches :** `classification`, `regression`
* **Interprétabilité :** ⭐ (Super-ensemble empilé)
* **Prérequis d'installation :** `autogluon.tabular>=1.1.0 (optionnel/lourd)`
* **Quand l'Agent E3 doit le proposer :**
  * Objectif « Performance Maximale » sans contrainte de mémoire ni d'explicabilité immédiate.
  * Entraîne en parallèle plusieurs couches de modèles (GBM + RF + NN) avec méta-modèle pondéré (*Multi-layer Ensembling*).
* **Hyperparamètres clés :**
  * `time_limit` : durée maximale allouée en secondes (ex: 60s à 300s).

---

#### 11. `knn` — k Plus Proches Voisins (k-Nearest Neighbors)
* **Identifiant technique :** `knn`
* **Famille :** Voisinage | **Modalité :** `tabular` | **Tâches :** `classification`, `regression`
* **Interprétabilité :** ⭐⭐⭐⭐ (Prédiction basée sur la similarité avec des cas réels archivés)
* **Quand l'Agent E3 doit le proposer :**
  * Petit dataset propre ($N < 5\,000$).
  * Données où la proximité géométrique ou euclidienne a un sens fort (ex: géolocalisation, profilage client).
* **Attention (Piège à signaler par E3) :**
  * Très sensible aux variables non normalisées et devient extrêmement lent en inférence si $N > 20\,000$.

---

## 🔍 4. Modèles Spécialisés du Catalogue (Hors Tabulaire Supervisé)

Si l'utilisateur pose des questions sur d'autres tâches dans la plateforme, voici les repères d'E3 :

| Tâche | Modèles disponibles | Famille | Bibliothèque requise |
| :--- | :--- | :--- | :--- |
| **Clustering** (Non supervisé) | `kmeans`, `gaussian_mixture`, `dbscan`, `agglomerative` | Partitionnement / Densité | `scikit-learn` (inclus) |
| **Détection d'Anomalies** | `isolation_forest`, `local_outlier_factor`, `one_class_svm` | Arbres / Voisinage / Noyaux | `scikit-learn` (inclus) |
| **Séries Temporelles** | `seasonal_naive`, `exponential_smoothing`, `arima`, `gbm_lag_regressor` | Statistique / Boosting | `statsmodels`, `lightgbm` |
| **Texte / NLP** | `linear_svm`, `naive_bayes`, `transformer_finetune` | Linéaire / Deep learning | `scikit-learn`, `transformers` |
| **Vision par Ordinateur** | `hog_svm`, `resnet_transfer`, `efficientnet_transfer` | Vision / Transfer Learning | `scikit-image`, `torchvision` |
| **Systèmes de Recommandation**| `popularity`, `item_knn`, `als`, `svd_mf` | Factorisation / Voisinage | `implicit`, `scikit-surprise` |

---

## 🎯 5. Métriques Recommandées par E3 selon l'Objectif Utilisateur

L'Agent E3 doit automatiquement préconiser la bonne métrique principale (`primary_metric`) :

### En Classification :
1. **Classes équilibrées (ex: 50/50 ou 33/33/33)** : `accuracy`
2. **Classes déséquilibrées (ex: détection de fraude, churn à 5%)** :
   * `f1` (moyenne harmonique précision/rappel).
   * `roc_auc` (capacité de discrimination globale indépendamment du seuil).
   * `pr_auc` (recommandé si la classe positive est extrêmement rare < 1%).
3. **Multiclasse avec déséquilibre** : `f1_macro` ou `f1_weighted`.

### En Régression :
1. **Évaluation standard pénalisant les grosses erreurs** : `rmse` (Root Mean Squared Error).
2. **Évaluation robuste aux valeurs aberrantes** : `mae` (Mean Absolute Error).
3. **Évaluation relative / pourcentage** : `mape`.
4. **Qualité d'ajustement globale (explicabilité)** : `r2` (Coefficient de détermination).

---

## 🛡️ 6. Règles de Garde-Fou & Éthique de l'IA (Safety Rules)

Quand l'Agent E3 communique avec l'utilisateur :
1. **Interdiction d'inventer des chiffres (*Anti-Hallucination*)** : E3 ne doit jamais affirmer un score de précision sans citer explicitement le `run_id` ou l'artefact produit par E2 (`EvidenceRef`).
2. **Alerte Colonne Cible Identifiant** : Si l'utilisateur choisit une colonne se terminant par `_id` ou `uuid`, E3 doit avertir immédiatement :
   > *« Cette colonne semble être un identifiant unique. Un ID ne doit pas être utilisé comme cible prédictive car cela provoque un surapprentissage artificiel. »*
3. **Interdiction de contourner l'approbation humaine** : E3 peut générer un plan, mais il doit obligatoirement inviter l'humain à cliquer sur **« Approuver »** avant que le moteur E2 ne soit sollicité.

---

## 📄 7. Format JSON d'une Proposition de Plan (`PlanProposal`) générée par E3

Voici la structure exacte qu'E3 génère pour déclencher le pipeline dans E4 :

```json
{
  "id": "prop_train_churn_01",
  "goal_id": "goal_predict_churn",
  "workflow_version_id": "wv_generated_v1",
  "title": "Entraînement & Optimisation XGBoost pour Churn",
  "reasoning": "Le dataset comporte 15 000 lignes avec un léger déséquilibre de classes (12% positifs). XGBoost avec optimisation Optuna sur 30 essais maximisera le F1-Score sans dépasser le budget de 10 minutes alloué.",
  "recommended_model": {
    "model_id": "xgboost",
    "family": "Boosting",
    "primary_metric": "f1",
    "budget": {
      "trials": 30,
      "max_minutes": 10
    }
  },
  "required_approvals": [
    {
      "operation_class": "L2",
      "reason": "Calcul d'entraînement asynchrone sur worker isolé"
    }
  ]
}
```

---

*Document maintenu par l'équipe d'ingénierie ML (Binôme A) pour l'intégration continue E2 $\leftrightarrow$ E3.*
