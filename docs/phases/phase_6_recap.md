# Récapitulatif Phase 6 — Registre de Modèles (`Model Registry`) & Cycle de Vie

---

## 🎯 C'est quoi cette phase en mots très simples ?

Dans les phases précédentes, nous avons entraîné des modèles, trouvé leurs meilleurs réglages avec Optuna et tracé leurs scores avec MLflow.  
Mais une fois qu'un modèle a obtenu le meilleur score, que fait-on ?  
> **« On ne met jamais un modèle brut en production sans le tamponner officiellement, lui donner un numéro de version immuable et documenter sa recette de fabrication ! »**

C'est le rôle du **Model Registry (Registre de Modèles)** :
* C'est le « catalogue certifié » des modèles prêts à l'emploi.
* Il permet de savoir exactement quel modèle fait quoi, quelle version est actuellement active en **Production**, quelle version est en test (**Staging**), et quelles sont les versions candidates (**Candidate**).

---

## 🛠️ Qu'avons-nous fait étape par étape ?

### 1. Définition des schémas de données (`app/schemas.py`)
Nous avons ajouté deux schémas clairs pour l'API :
* `ModelRegisterRequest` : pour demander l'enregistrement officiel d'un modèle issu d'un entraînement (`run_id`, `name`, `alias`, `input_schema`).
* `ModelAliasUpdateRequest` : pour changer son statut de déploiement (`candidate`, `staging`, `production`).

### 2. Création du service de registre (`app/registry/service.py`)
Ce service gère toute la logique métier :
* **Vérification du Run parent** : Impossible d'enregistrer un modèle imaginaire ! Le service vérifie que l'entraînement (`run_id`) a bien eu lieu en base de données.
* **Numérotation automatique séquentielle** : Si un modèle « Churn Predictor » existe déjà en version 1, la prochaine version devient automatiquement la **version 2**.
* **Attribution des empreintes et artefacts** : Récupération automatique du fichier de modèle (`.joblib`) et de sa signature cryptographique SHA-256 (`checksum`).
* **Capture automatique de l'environnement** : Enregistrement des versions exactes de Python, Scikit-Learn, XGBoost, etc., pour garantir une reproductibilité parfaite.
* **Gestion intelligente de la Production** : Si un nouveau modèle est promu en `production`, l'ancien modèle de production est automatiquement rétrogradé en `staging` pour éviter tout conflit !

### 3. Exposition des routes dans l'API (`app/main.py`)
* `POST /models/register` : Enregistre une nouvelle version certifiée.
* `GET /models/registry` : Liste les modèles certifiés, filtrables par projet (`project_id`).
* `GET /models/registry/{id}` : Retourne la fiche d'identité complète du modèle, avec toutes ses métadonnées et son entraînement d'origine attaché.
* `PATCH /models/registry/{id}/alias` : Permet de promouvoir le modèle (ex: passer de `candidate` à `production`).

---

## 🧪 Les tests réalisés et résultats

1. **Cycle de vie complet testé par script** :
   * Enregistrement du modèle `Churn Predictor XGBoost` en alias `candidate` (Version 1).
   * Promotion réussie de ce modèle en `production` via `PATCH /models/registry/{id}/alias`.
   * Consultation du détail du modèle : le modèle est bien lié au run d'origine `run_xgb_01`.

2. **Suite de tests microservices** :
   * Commande : `pytest tests/test_microservices.py tests/test_pipeline_types.py`
   * **Résultat : 32 tests sur 32 réussis à 100% (0 échec)**.

---

## 📂 Fichiers créés et modifiés

| Fichier | Rôle dans la Phase 6 |
|:---|:---|
| `app/registry/service.py` | Logique d'enregistrement, versionnage incrémental et gestion des alias. |
| `app/registry/__init__.py` | Exportation du service de registre. |
| `app/schemas.py` | Ajout de `ModelRegisterRequest` et `ModelAliasUpdateRequest`. |
| `app/main.py` | Ajout des routes `POST /models/register` et `PATCH /models/registry/{id}/alias`. |

---

## 🚀 Quelle est la prochaine étape (Phase 7) ?
Maintenant que nos modèles certifiés sont enregistrés et versionnés, nous allons passer à la **Phase 7 : Le Moteur d'Inférence Réel (`POST /inference/predict`)**.  
Elle permettra d'utiliser le modèle chargé depuis son fichier de poids pour faire de vraies prédictions en direct sur de nouvelles données entrantes !
