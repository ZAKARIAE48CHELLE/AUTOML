# Modèles de churn : comparaison et promotion (24/12/2026)

La promotion est enregistrée dans la base de données (registre E2, journal E4), pas dans Git. Ce document en garde la trace.

## Projet de démonstration (800 lignes synthétiques)

**`classification-model` v2 est promu en production** ; v1 passe en staging. Même algorithme (régression logistique, C = 1),
même split ; v2 utilise toutes les colonnes préparées (ville, type de contrat), que v1 ignorait.

| Test final (160 clients) | v1 | v2 | v2, seuil 40 % |
|---|---|---|---|
| ROC AUC | 0,734 | **0,834** | 0,834 |
| Exactitude | 74,4 % | **75,6 %** | 74,4 % |
| Départs détectés (sur 46) | 18 | 21 | 26 |
| Fausses alertes | 13 | 14 | 21 |

- Le gain d'exactitude de v2 (2 clients) n'est pas significatif ; celui de ROC AUC l'est (IC 95 % : +0,06 à +0,15).
- Le seuil de 40 % n'est pas appliqué : il détecte plus de départs mais baisse l'exactitude sur le test final.
- Le fichier de v1 a été perdu lors d'une reconstruction du conteneur E2 : v1 ne peut plus prédire.

## Données publiques IBM Telco Customer Churn (7 043 clients, 19 variables)

Source : <https://github.com/IBM/telco-customer-churn-on-icp4d> (Apache 2.0). Espaces retirés autour des valeurs
(`TotalCharges` vide pour 11 clients), `customerID` exclu. 5 634 clients pour l'entraînement et la validation, 1 409 pour le test final.

| Modèle | Essais | ROC AUC (validation) |
|---|---|---|
| **XGBoost** | 40 | **0,841** |
| LightGBM | 40 | 0,841 |
| CatBoost | réglages fixes | 0,838 |
| Gradient boosting | réglages fixes | 0,834 |
| Régression logistique | 20 | 0,830 |

XGBoost retenu (`n_estimators` 1231, `learning_rate` 0,00154, `max_depth` 6), enregistré sous `telco-churn` v1, **non promu**.

| Test final (1 409 clients) | XGBoost | Toujours « reste » |
|---|---|---|
| ROC AUC | 0,837 (IC 95 % : 0,814 à 0,859) | 0,5 |
| Exactitude | 80,0 % | 73,5 % |
| Départs détectés (sur 374) | 186 (50 %) | 0 |
| Fausses alertes | 94 | 0 |

## Comparaison des trois recettes sur les données IBM Telco

Chaque recette est réentraînée sur les mêmes 4 507 clients et évaluée sur les mêmes 1 409 clients de test (seuil de 50 %).
v1 : régression logistique, colonnes numériques seules. v2 : régression logistique, toutes les colonnes préparées.
XGBoost : toutes les colonnes préparées, hyperparamètres optimisés.

| Test final (1 409 clients) | Recette v1 | Recette v2 | XGBoost |
|---|---|---|---|
| Exactitude | 78,1 % | 79,8 % | **80,0 %** |
| ROC AUC | 0,808 | **0,844** | 0,837 |
| Départs détectés (sur 374) | 167 (45 %) | **206 (55 %)** | 186 (50 %) |
| Fausses alertes | 101 | 116 | **94** |

- v2 contre v1 : gain de ROC AUC significatif (+0,035 ; IC 95 % : +0,020 à +0,049), dû à la préparation des données.
- XGBoost contre v2 : pas de différence démontrée (ROC AUC −0,006 ; IC 95 % : −0,016 à +0,004).

Les modèles enregistrés des deux projets n'utilisent pas les mêmes données : leurs scores ne se comparent pas directement.
