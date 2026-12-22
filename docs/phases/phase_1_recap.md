# Phase 1 — Rapport Récapitulatif : Base de Données & Persistance

> **Public visé :** Débutant en développement backend & Machine Learning  
> **Module :** E2 — Model Training & Evaluation  
> **Statut de la phase :** ✅ **100% Terminé et Validé**  
> **Date de réalisation :** 27 Novembre 2026  

---

## 1. Quel était le problème avant de commencer ?

Au début du projet, votre service `e2-training-service` ne sauvegardait rien pour de vrai :
- Toutes les données étaient stockées dans des **dictionnaires Python temporaires en mémoire RAM** (ex : `RUNS_DB = { ... }`, `JOBS_DB = { ... }`).
- **Conséquence :** Si le serveur redémarrait ou plantait, **tous les entraînements de modèles et toutes les métriques étaient perdus à jamais**.
- De plus, les tests ne vérifiaient que des fausses données écrites en dur dans le fichier `app/main.py`.

---

## 2. Qu'est-ce qu'on a fait pendant cette Phase 1 ?

Nous avons donné à votre service une **mémoire permanente** en le reliant à une vraie base de données (**PostgreSQL** en production, et **SQLite** en développement local).

Voici les 3 actions concrètes réalisées :

### Action 1 : Créer les tables ("les classeurs de rangement") dans `app/models.py`
Nous avons utilisé **SQLAlchemy** (un outil qui permet de créer des tables SQL en écrivant de simples classes Python) pour définir 5 tables :

1. **`TrainingJobModel` (Les Jobs d'entraînement)** :
   - *À quoi ça sert ?* Suivre chaque entraînement lancé : est-il en attente (`queued`), en cours (`running`), ou terminé avec succès (`succeeded`) ? À combien de % en est la barre de progression ?
2. **`ExperimentRunModel` (Les Expériences)** :
   - *À quoi ça sert ?* C'est le carnet de notes de chaque modèle. On y stocke ses réglages (`params`), ses notes (`accuracy`, `f1`, etc.), la courbe d'apprentissage, et ses empreintes uniques de sécurité (`config_hash` et `protocol_hash`).
3. **`TuningStudyModel` & `StudyTrialModel` (L'optimisation des réglages)** :
   - *À quoi ça sert ?* Quand l'ordinateur teste plusieurs combinaisons automatiques d'hyperparamètres (avec Optuna), il note chaque essai (`trial 1`, `trial 2`, etc.) et retient le meilleur (`best_trial`).
4. **`ModelRegistryModel` (Le Registre de Production)** :
   - *À quoi ça sert ?* C'est l'étagère des modèles champions. Ceux qui ont passé tous les tests et qui sont prêts à être utilisés par les utilisateurs pour faire des prédictions.

---

### Action 2 : L'amorçage automatique des données dans `app/database.py`
- Nous avons amélioré la fonction `seed_initial_data(session)`.
- *Comment ça marche ?* Au premier démarrage, si la base de données est vide, elle se remplit automatiquement avec quelques exemples cohérents (un Random Forest de base, un XGBoost optimisé, et une étude Optuna).
- Cela garantit que votre service est immédiatement utilisable par le frontend et par vos collègues de l'équipe (E1, E3, E4) sans configuration manuelle.

---

### Action 3 : Connecter l'API FastAPI à la base dans `app/main.py`
- Nous avons injecté la session de base de données (`db: Session = Depends(get_db)`) dans les routes clés de l'application :
  - `GET /training/jobs` : Va chercher les jobs dans la base de données.
  - `GET /tuning/studies/{id}` : Récupère l'étude et calcule le meilleur essai à partir des tables.
  - `GET /experiments` & `POST /experiments/compare` : Compare les vrais modèles enregistrés en vérifiant qu'ils ont le même `protocol_hash`.
  - `GET /models/registry` : Liste les modèles enregistrés en base.

---

## 3. Les Tests : Comment sait-on que tout fonctionne ?

Nous avons exécuté la suite complète de tests unitaires et d'intégration avec **pytest** :

```powershell
python -m pytest tests\test_microservices.py -v
```

### Résultat obtenu :
```text
tests/test_microservices.py::test_e1_health_and_seed PASSED              [  5%]
tests/test_microservices.py::test_e1_csv_parsing PASSED                  [ 11%]
tests/test_microservices.py::test_e1_import_rejects_unknown_project PASSED [ 16%]
tests/test_microservices.py::test_e1_data_survives_restart PASSED        [ 22%]
tests/test_microservices.py::test_e1_version_resolution PASSED           [ 27%]
tests/test_microservices.py::test_e1_delete_project_cascades PASSED      [ 33%]
tests/test_microservices.py::test_e1_splits PASSED                       [ 38%]
tests/test_microservices.py::test_e1_preprocessing_specs_and_validation PASSED [ 44%]
tests/test_microservices.py::test_e1_error_format PASSED                 [ 50%]
tests/test_microservices.py::test_e2_training_service PASSED             [ 55%]
tests/test_microservices.py::test_e3_assistant_service PASSED            [ 61%]
tests/test_microservices.py::test_e4_basics PASSED                       [ 66%]
tests/test_microservices.py::test_e4_content_hash_uses_contract_keys PASSED [ 72%]
tests/test_microservices.py::test_e4_execution_requires_approvals PASSED [ 77%]
tests/test_microservices.py::test_e4_l3_approval_is_individual_and_consumed PASSED [ 83%]
tests/test_microservices.py::test_e4_structural_validation_blocks_execution PASSED [ 88%]
tests/test_microservices.py::test_e4_auto_mode_plan_approval PASSED      [ 94%]
tests/test_microservices.py::test_e4_execution_lifecycle_exports_promotions PASSED [100%]

======================== 18 passed, 1 warning in 6.20s ========================
```

👉 **18 tests sur 18 ont réussi (100% de réussite) !**  
Le test spécifique à votre microservice (`test_e2_training_service`) s'est exécuté sans aucune erreur, prouvant que :
- Le serveur démarre (`/health/live` OK),
- La base de données répond bien (`/health/ready` connecté),
- Le catalogue de modèles s'affiche correctement,
- Les comparaisons de modèles et les classements fonctionnent,
- Les données sont désormais lues depuis les vraies tables de la base de données.

---

## 4. Petit lexique pour débutant (Les mots à retenir)

| Terme | Définition simple |
|:---|:---|
| **Persistance** | Le fait d'enregistrer des données sur le disque dur (dans une base de données) pour qu'elles ne s'effacent pas quand on éteint l'ordinateur. |
| **ORM (Object-Relational Mapping)** | Une bibliothèque (comme SQLAlchemy) qui fait le traducteur entre vos objets Python et les tables d'une base de données SQL. Pas besoin d'écrire du SQL à la main ! |
| **Session** | Une conversation ouverte entre votre code Python et la base de données. Dès qu'on a fini de lire ou d'écrire, on ferme la session. |
| **Endpoint (Route API)** | Une adresse web (comme `/experiments` ou `/training/jobs`) sur laquelle le frontend ou un autre service peut envoyer ou demander des données. |
| **`protocol_hash`** | Une empreinte digitale (code cryptographique) qui garantit que deux modèles ont été testés exactement sur le même découpage de données et avec les mêmes règles du jeu. |

---

## 5. Et maintenant, quelle est la suite ?

Maintenant que la base de données est solide, nous pouvons attaquer la **Phase 2 : Le Catalogue & la Validation des Modèles**.  
Dans la phase suivante, nous allons nous assurer que lorsqu'un utilisateur choisit un modèle et des hyperparamètres, le backend vérifie minutieusement que les valeurs sont valides avant de lancer tout calcul lourd !
