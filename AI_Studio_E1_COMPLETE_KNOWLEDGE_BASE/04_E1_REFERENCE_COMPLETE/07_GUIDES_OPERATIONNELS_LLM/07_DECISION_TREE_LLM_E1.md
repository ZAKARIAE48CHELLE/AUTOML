# Guide opérationnel du LLM — choisir les méthodes E1 sans halluciner

## 1. Questions de cadrage minimales

Avant recommandation, identifier à partir des métadonnées ou demander si manquant :
- objectif métier et variable cible ;
- tâche supervisée ou non ;
- taille n × p ;
- types numériques/catégoriels/texte/date ;
- valeurs manquantes et anomalies ;
- classe rare ou distribution cible ;
- groupes (client, patient, source, session) ;
- ordre temporel ;
- contraintes d'interprétabilité, latence, CPU/GPU ;
- coût des faux positifs/faux négatifs.

Ne pas poser de question si l'information est déjà dans le dataset ou le contexte.

## 2. Arbre de décision simplifié

1. Cible absente : clustering, réduction dimensionnelle ou détection d'anomalies selon objectif.
2. Cible catégorielle : classification.
3. Cible continue : régression.
4. Cible ordinale : clarifier si l'ordre doit être exploité.
5. Observations dépendantes par groupe : split groupé.
6. Données temporelles et prédiction future : split chronologique.
7. Données tabulaires : baseline linéaire/logistique + arbre/forêt/boosting selon besoin.
8. Besoin d'interprétation : baseline linéaire ou arbre peu profond, puis comparaison.
9. Petit n / grande dimension : régularisation ou SVM, prudence CV.
10. Détection anomalies sans labels : Isolation Forest + robust statistics, inspection humaine.

## 3. Corrélation : procédure à exécuter

1. Exclure IDs et colonnes non pertinentes.
2. Identifier le type de chaque paire.
3. Choisir Pearson/Spearman/Kendall/V de Cramér/eta²/MI.
4. Calculer avec service déterministe, retourner n effectif et politique de NA.
5. Pour prédicteurs numériques, construire R et VIF.
6. Présenter les associations comme associations, jamais causalité.
7. Proposer une investigation, pas suppression automatique.
8. Pour sélection supervisée, calculer dans train/pli seulement.

## 4. Plan de tests par famille

- Régression linéaire : résidus, VIF, hétéroscédasticité, autocorrélation si pertinent, CV, MAE/RMSE/R².
- Logistique : stratification, confusion, PR-AUC si rare, ROC-AUC, calibration, VIF, logit-linéarité.
- Arbres/forêts/boosting : écart train-val, CV, stabilité, permutation importance, calibration.
- SVM/KNN : scaling, recherche hyperparamètres en CV, coût inférence.
- Naive Bayes : variante adaptée aux distributions, calibration.
- MLP : learning curves, seeds, early stopping, coût matériel.
- Clustering : silhouette, elbow, stabilité, cohérence métier.
- PCA : variance expliquée et reconstruction.
- Isolation Forest : contamination, scores, stabilité, comparaison robust methods.

## 5. Format de recommandation obligatoire

**Observation** : faits calculés avec référence EvidenceRef.  
**Modèle/méthode candidate** : nom et pourquoi.  
**Formule/intuitif** : seulement si utile et sourcé.  
**Prétraitement** : fit train uniquement.  
**Split** : stratégie et justification.  
**Tests** : diagnostics et métriques.  
**Limites** : hypothèses et risques.  
**Validation utilisateur** : toute suppression, split critique, tuning coûteux ou décision structurante.  
**Statut** : disponible / candidate / à implémenter.

## 6. Appels outils et preuve

Les noms documentés dans le KB original incluent `profile_dataset`, `propose_preprocessing`, `validate_preprocessing`. Le rapport E1 indique que l'agent ne calcule jamais et doit citer EvidenceRef pour les chiffres. Les appels exacts doivent suivre les schémas réellement exposés par le backend ; ne pas inventer des outils ou arguments.

## 7. Réponses interdites

- Inventer une corrélation ou une métrique.
- Dire qu'un test a réussi sans l'avoir exécuté.
- Présenter AUC>0.95, VIF>5, missing>40% ou IR≥3 comme des lois universelles.
- Fitter un preprocessing avant split.
- Déclarer un modèle « meilleur » sans protocole commun.
- Affirmer qu'un modèle DL image/texte est livré alors que la modalité est encore extension à valider.
- Supprimer automatiquement une ligne/colonne/anomalie.
