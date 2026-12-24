# Récapitulatif Phase 9 — Extension Deep Learning & Paradigmes AutoML (`GATE_DL_OPEN`, PyTorch MLP, TabPFN & Export Haute Performance)

---

## 🎯 C'est quoi cette phase en mots très simples ?

Dans les phases précédentes, nous avons intégré des algorithmes d'apprentissage automatique dits « classiques » (Random Forest, Régression Logistique, Gradient Boosting...). Ces modèles sont très rapides et légers, mais pour certaines tâches complexes ou pour les compétitions de haut niveau, le **Deep Learning (apprentissage profond)** offre une puissance d'expression inégalée.

Cependant, le Deep Learning pose un défi majeur :
* **Un réseau de neurones consomme énormément de ressources (CPU, GPU, RAM)** et son temps de calcul peut bloquer des serveurs.
* **Solution d'ingénierie adoptée** : La porte de gouvernance **`GATE_DL_OPEN`**.
  * Par défaut (`GATE_DL_OPEN=false`), les modèles Deep Learning sont verrouillés (`disabled: true`). L'API refuse de lancer des calculs trop lourds pour protéger la plateforme.
  * Si l'administrateur ou le pipeline valide la porte (`GATE_DL_OPEN=true`), les architectures neuronales sont activées et prêtes à l'emploi !

---

## 🏗️ Ce que nous avons implémenté concrètement

### 1. Gouvernance dynamique avec la porte `GATE_DL_OPEN`
* **Vérification dynamique dans l'API (`app/main.py`)** :
  * `is_gate_dl_open()` inspecte les variables d'environnement en temps réel.
  * `GET /models/catalog` : Passe automatiquement `disabled = false` pour le modèle `mlp` dès que la porte est ouverte.
  * `POST /training/validate` : Retourne le code d'erreur officiel `T_GATE_DL` si un utilisateur tente de configurer un modèle neuronal alors que la porte est fermée.
  * `POST /training/jobs` et nœuds DAG (`POST /internal/nodes/train-model`) : Rejettent immédiatement les requêtes non autorisées avec l'erreur `GATE_DL_CLOSED`.

---

### 2. Réseau de neurones tabulaire PyTorch (`app/engine/dl_models.py`)
Nous avons conçu deux estimateurs complets conformes au standard Scikit-Learn (`fit`, `predict`, `predict_proba`) :
* **`PyTorchMLPClassifier`** (pour la classification binaire et multi-classes)
* **`PyTorchMLPRegressor`** (pour la régression continue)

**Architecture du réseau :**
1. **Couches denses dynamiques** : Paramétrables via `hidden_layers` (ex: `"128,64"` ou `"64,32"`).
2. **Normalisation par lot (`BatchNorm1d`)** : Stabilise et accélère la convergence mathématique des gradients.
3. **Fonctions d'activation non-linéaires (`ReLU`)** : Permet au modèle d'apprendre des relations complexes entre les variables.
4. **Régularisation par abandon (`Dropout`)** : Évite le surapprentissage (*overfitting*).
5. **Boucle d'entraînement PyTorch native** : Optimiseur Adam, fonction de perte *Cross-Entropy* ou *MSE*, et mini-batching automatique.

---

### 3. Modèle de fondation tabulaire : Le paradigme TabPFN
Inspiré de nos recherches dans `automl_projects/07_tabpfn_project`, nous avons intégré l'estimateur **`TabPFNTabularEstimator`** :
* **Le concept révolutionnaire** : Alors qu'un modèle classique nécessite des milliers d'itérations de descente de gradient, **TabPFN est un Transformer pré-entraîné** qui effectue un apprentissage *« en contexte »* (*In-Context Learning*).
* **Temps d'entraînement : 0 seconde** ! L'ensemble du jeu de données d'apprentissage est injecté directement dans la mémoire d'attention du modèle.
* **Inférence instantanée** pour les jeux de données tabulaires restreints (< 1000 lignes).

---

### 4. Exportation Haute Performance (TorchScript C++ & MOJO)
Pour répondre aux contraintes de latence industrielle (< 1 à 5 millisecondes) sans dépendre d'un environnement Python lourd :
* **Compilation TorchScript (`torch.jit.trace`) / ONNX** : Le graphe computationnel du réseau est tracé et compilé en binaire machine autonome.
* **Export de métadonnées MOJO (`export_mojo_manifest`)** : Génère un manifeste standardisé inspiré de H2O MOJO pour le déploiement sur microservices haute fréquence C++ ou Java.

---

## 📊 Synthèse des Paradigmes AutoML capitalisés (Projet `automl_projects`)

Notre service E2 s'enrichit des enseignements clés documentés dans `automl_projects/MASTER_AUTOML_MANUAL.md` :

| Framework / Paradigme | Stratégie & Rôle dans E2 | Latence d'inférence | Cas d'usage recommandé |
| :--- | :--- | :---: | :--- |
| **PyTorch Tabular MLP** | Réseau profond adapté aux données tabulaires avec porte `GATE_DL_OPEN` | $1 - 5\text{ ms}$ (TorchScript/ONNX) | Grands volumes tabulaires non-linéaires |
| **TabPFN** | Modèle de fondation tabulaire en inférence directe sans boucle d'entraînement | $5 - 20\text{ ms}$ | Petits jeux de données cliniques ou critiques (< 1000 lignes) |
| **Optuna (TPE + Pruning)** | Optimisation bayésienne des hyperparamètres | N/A (Entraînement) | Recherche fine d'hyperparamètres sur modèle sélectionné |
| **FLAML / BlendSearch** | Recherche frugale sous budget temps strict | N/A (Entraînement) | Pipelines contraints par le temps et les coûts |
| **H2O MOJO** | Sérialisation binaire compilée hors-Python | **$< 1\text{ ms}$** | Microservices financiers et scoring temps réel |
| **Ensembles Scikit/XGB** | Forêts Aléatoires et Boosting d'arbres de décision | $2 - 10\text{ ms}$ | Baseline robuste et rapide pour 90% des cas tabulaires |

---

## 🧪 Résultats des Tests Automatisés

Un ensemble complet de tests unitaires et d'intégration a été exécuté dans `tests/test_e2_deep_learning.py` :
1. **Test `test_gate_dl_closed_by_default`** :
   * Modèle `mlp` désactivé dans le catalogue (`disabled: true`).
   * Validation rejetée avec le code contractuel `T_GATE_DL`.
   * Entraînement HTTP et nœud DAG bloqués avec code `GATE_DL_CLOSED`.
2. **Test `test_gate_dl_opened_and_pytorch_training`** :
   * Modèle `mlp` déverrouillé (`disabled: false`).
   * Entraînement réel d'un réseau de neurones PyTorch avec calcul de métriques F1 réelles.
   * Enregistrement dans le Registre de Modèles et prédictions probabilistes réussies en temps réel.
3. **Test `test_dl_models_unit_and_onnx_export`** :
   * Validation unitaire du classifieur et du régresseur PyTorch MLP.
   * Validation de l'inférence en contexte TabPFN.
   * Export binaire haute performance et manifeste MOJO validés.

---

## 🏆 Statut de la Phase
* **Linter `ruff`** : 0 erreur (PEP 8 validé).
* **Suite de tests globale** : 36/36 tests réussis avec 100% de succès.
