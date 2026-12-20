# Rapport de Finalisation — E1 : Data Intelligence & Pipeline Engineering

**Projet** : AI Studio — AutoML (module E1)  
**Branche Git** : `pfa`  
**Dépôt** : https://github.com/ZAKARIAE48CHELLE/AUTOML.git  
**Date** : 20 décembre 2026  

---

## 1. Résumé exécutif

Les **5 points restants** identifiés lors du test end-to-end E1 ont été implémentés, intégrés derrière l'API Gateway (`nginx`), redéployés dans Docker, et validés de bout en bout par tests unitaires, build frontend et tests **E2E en navigateur réel**.

| Point | Fonctionnalité | Statut |
|---|---|---|
| **1** | Distinction nouveau découpage / découpage réutilisé (`already_exists`) | **PASS** |
| **2** | Champs dynamiques du formulaire de split selon le type de tâche | **PASS** |
| **3** | Documentation & implémentation Mann-Whitney U et Wilcoxon dans la KB E1 | **PASS** |
| **4** | Endpoint catalogue des tests statistiques exécutables (`GET /api/v1/stat-tests`, `GET /stat-tests`) | **PASS** |
| **5** | Onglet « Tests statistiques » réellement exécutable dans l'interface | **PASS** |

---

## 2. Détail des modifications réalisées

### Backend E1 (`services/e1-data-service`)
- **`app/schemas.py`** :
  - Ajout du schéma `SplitCreateResponse` (`success`, `already_exists`, `split_id`, `checksum`, `message`).
  - Ajout du schéma `StatTestRunRequest` (exécution par tableaux manuels ou par colonnes de dataset).
- **`app/stat_tests.py`** *(nouveau fichier)* :
  - Source unique de vérité `STAT_TESTS_REGISTRY` exposant 5 tests exécutables basés sur SciPy : **Pearson**, **Spearman**, **Kendall**, **Mann-Whitney U**, **Wilcoxon Signed-Rank**.
  - Entrées intégrées `BUILTIN_KB_ALGORITHMS` pour **Mann-Whitney U** et **Wilcoxon Signed-Rank** (formules mathématiques, hypothèses, gestion des ex æquo / différences nulles, interprétations et limites).
- **`app/knowledge_base.py`** :
  - Intégration de `BUILTIN_KB_ALGORITHMS` dans la recherche et le détail d'algorithmes de la base de connaissances E1.
- **`app/main.py`** :
  - Mise à jour de `POST /splits` pour retourner explicitement `already_exists: true/false`.
  - Ajout des endpoints `GET /api/v1/stat-tests`, `GET /stat-tests`, `POST /api/v1/stat-tests/run`, `POST /stat-tests/run`.
- **`requirements.txt`** :
  - Ajout de `scipy>=1.11.0`.

### API Gateway (`services/api-gateway`)
- **`nginx.conf`** :
  - Ajout de `stat-tests` et `api/v1/stat-tests` dans le routage E1 (`location ~ ^/(auth|projects|datasets|preprocessing|splits|stat-tests|api/v1/stat-tests)(/|$)`).
  - Résolution du `OPTIONS 405 Not Allowed` et des erreurs CORS sur `/stat-tests`.

### Frontend (`apps/web`)
- **`src/api/data.ts`** :
  - Mise à jour du typage `SplitCreateResponse`.
  - Ajout de `statTests()` et `runStatTest()` + types TypeScript associés.
- **`src/modules/data/DatasetDetail.tsx`** :
  - **`SplitsTab`** : notification conditionnelle (`already_exists: true` → *« Ce découpage existe déjà. L'ancien découpage a été réutilisé. »*, `false` → *« Nouveau découpage créé avec succès. »*) et sélecteur de type de tâche masquant et excluant du payload les champs non pertinents.
  - **`TestsTab`** : chargement dynamique du catalogue depuis `/stat-tests`, sélection de colonnes numériques ou saisie manuelle, exécution via `POST /stat-tests/run`, affichage statistique / p-value / alpha / décision / interprétation / avertissements et historique des exécutions.
- **`src/mock/handlers/data.ts`** :
  - Alignement du mock `POST /splits` avec le contrat `already_exists`.

### Tests (`tests/test_e1_finalization.py`)
- Suite de 7 tests pytest couvrant la réutilisation des splits, le catalogue API, la conformité numérique avec SciPy (Mann-Whitney U, Wilcoxon avec différences nulles), l'exécution sur colonnes de dataset / saisie manuelle et la présence des entrées KB.

---

## 3. Résultats de validation

### Tests automatisés
- **Backend E1** (`python -m pytest tests/test_e1_finalization.py -v`) : **7 passed**.
- **Suite backend globale** (`python -m pytest tests/ -v`) : **58 passed** (tous les tests E1, E3, E4 et Admin passent ; 5 échecs préexistants dans E2 liés à l'absence de `optuna` dans l'environnement Python local).
- **Frontend TypeScript** (`npm run typecheck`) : **0 erreur**.
- **Frontend Build** (`npm run build`) : **succès** (`2673 modules transformed`).
- **Frontend Vitest** (`npm test`) : **9 fichiers / 56 tests passed**.

### Validation API & CORS (`:8001` et Gateway `:8080`)
- `GET http://127.0.0.1:8001/stat-tests` : **200 OK** (5 tests exécutables).
- `OPTIONS http://127.0.0.1:8080/stat-tests` (`Origin: http://127.0.0.1:5173`) : **204 No Content** (en-têtes CORS valides).
- `GET http://127.0.0.1:8080/stat-tests` : **200 OK** (catalogue identique).

### Validation E2E navigateur réel (`http://127.0.0.1:5173`, `telco_churn.csv`)
- **Test A — Split reuse** : **PASS** (`seed 42` réutilisé avec message explicite, `seed 101` crée un nouveau split).
- **Test B — Formulaire dynamique** : **PASS** (classification/régression tabulaires, texte, images, recommandation).
- **Test C — Tests statistiques** : **PASS** (exécution réelle des 5 tests via `:8080/stat-tests/run`, affichage statistique / p-value / décision / interprétation / historique) :
  - **Pearson** : `-0.108899`, p = `1.3475e-1` (`Fail to reject H0`)
  - **Spearman** : `-0.107939`, p = `1.3825e-1` (`Fail to reject H0`)
  - **Kendall** : `-0.073596`, p = `1.3455e-1` (`Fail to reject H0`)
  - **Mann-Whitney U** : `9202`, p = `1.3056e-18` (`Reject H0`)
  - **Wilcoxon Signed-Rank** : `2775`, p = `1.0683e-16` (`Reject H0`)
- **Erreurs console / réseau** : **0**.

---

*Livrable prêt à être transmis par email.*
