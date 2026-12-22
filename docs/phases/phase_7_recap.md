# Récapitulatif Phase 7 — Moteur d'Inférence Réel & Validation de Schéma (`POST /inference/predict`)

---

## 🎯 C'est quoi cette phase en mots très simples ?

Dans les phases précédentes, nous avons entraîné des modèles, optimisé leurs hyperparamètres avec Optuna, tracé leurs scores avec MLflow et enregistré leurs versions certifiées dans le Registre de Modèles.  
Mais pourquoi crée-t-on un modèle d'IA au départ ?  
> **« Le but final d'un modèle d'IA, c'est de prédire l'avenir sur de nouvelles données qu'il n'a jamais vues ! »**

C'est ce qu'on appelle **l'inférence** (ou le « scoring » en production) :
* Un utilisateur ou une application envoie des données (ex: l'ancienneté d'un client et son tarif mensuel).
* Le modèle calcule et répond immédiatement :  
  * **La prédiction** (ex: `Yes` ce client va partir, ou `No` il va rester).
  * **La probabilité** (ex: `[0.15, 0.85]`, soit 85% de certitude).
  * **Les classes** (ex: `["No", "Yes"]`).
  * **Les alertes de schéma** (ex: s'il manque des colonnes dans la demande).

---

## 🛠️ Qu'avons-nous fait étape par étape ?

### 1. Création du moteur d'inférence (`app/inference/engine.py`)
Nous avons conçu un moteur complet qui remplace l'ancienne règle factice :
* **Chargement dynamique d'artefacts (`.joblib`)** : Le moteur retrouve le fichier de poids du modèle enregistré sur le disque et le charge en mémoire.
* **Cache en mémoire LRU (`_MODEL_CACHE`)** : Pour ne pas relire le fichier sur le disque à chaque requête (ce qui ralentirait les prédictions), les modèles récemment utilisés restent en mémoire vive (RAM) pour des réponses sub-milliseconde.
* **Estimateur de repli calibré** : Si un modèle certifié n'a pas encore de fichier physique généré, un estimateur d'apprentissage automatique de repli est utilisé pour garantir la continuité de service.

### 2. Validation intelligente des données d'entrée (`validate_and_prepare_features`)
* **Inspection du schéma (`input_schema`)** : Le moteur compare les colonnes reçues avec celles requises par le modèle.
* **Génération d'alertes non bloquantes (`schema_warnings`)** : Si une colonne obligatoire est manquante ou vide, l'API ne plante pas avec une erreur 500 ; elle informe clairement le client dans `schema_warnings` (ex: `Colonne 'contract_type' manquante ou nulle dans 2 enregistrement(s)`).
* **Vectorisation numérique** : Conversion automatique des dictionnaires JSON en matrice 2D NumPy compatible avec les estimateurs Scikit-Learn et XGBoost.

### 3. Connexion de la route dans l'API (`app/main.py`)
* La route `POST /inference/predict` a été modernisée pour appeler directement `run_inference(db, req)`.
* Elle gère de manière transparente les requêtes unitaires, les requêtes par lots (*batch*) et les requêtes vides.

---

## 🧪 Les tests réalisés et résultats

1. **Test unitaire du moteur d'inférence** :
   * **Payload vide** : Retourne immédiatement la réponse par défaut contractuelle (`predictions: ['No']`, probabilités valides).
   * **Requête unitaire** : Prédiction valide sur `mv_xgb_prod` avec calcul de probabilités (`[0.7, 0.3]`).
   * **Requête par lots avec colonnes manquantes** : 2 prédictions générées avec détection exacte des 2 colonnes manquantes dans `schema_warnings`.

2. **Suite de tests microservices** :
   * Commande : `pytest tests/test_microservices.py tests/test_pipeline_types.py`
   * **Résultat : 32 tests sur 32 réussis à 100% (0 échec)**.

---

## 📂 Fichiers créés et modifiés

| Fichier | Rôle dans la Phase 7 |
|:---|:---|
| `app/inference/engine.py` | Moteur d'inférence, cache LRU, validation de schéma et calcul de prédictions. |
| `app/inference/__init__.py` | Exportation de la fonction `run_inference`. |
| `app/main.py` | Remplacement du mock heuristique dans `POST /inference/predict`. |

---

## 🚀 Quelle est la prochaine étape (Phase 8) ?
Maintenant que le cœur d'entraînement, de tuning, de traçabilité, de registre et d'inférence est 100% réel et opérationnel, nous pouvons aborder la **Phase 8 : Les Handlers des 5 Nœuds DAG d'E4 & Gouvernance de plateforme**.  
Elle permettra d'intégrer formellement les nœuds de workflow graphiques (`train.model`, `train.tune`, `eval.compare`, `eval.final_test`, `model.register`) avec les approbations de sécurité (L0, L2, L3) !
