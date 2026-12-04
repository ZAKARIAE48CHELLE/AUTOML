# Matrice des tests, diagnostics et évaluations par modèle

**Statut :** [SOURCE-E1] pour les règles explicitement dans E1 ; [COMPLÉMENT-TECHNIQUE] pour les diagnostics additionnels.

## 1. Matrice synthétique

| Famille | Tests/diagnostics essentiels | Validation prédictive | Métriques principales |
|---|---|---|---|
| Régression linéaire | résidus vs fitted, Q-Q résidus, hétéroscédasticité, VIF, autocorrélation si séries | KFold / split adapté | MAE, RMSE, R² |
| Ridge/Lasso/Elastic Net | scaling, stabilité des coefficients, CV du lambda, colinéarité | CV imbriquée si sélection évaluée sans test final | MAE/RMSE/R² |
| Logistique | logit-linéarité, séparation, VIF, calibration, confusion matrix | StratifiedKFold | macro-F1, balanced accuracy, ROC-AUC, PR-AUC |
| Arbre | profondeur, taille feuille, stabilité, surapprentissage | CV + validation | mêmes métriques tâche |
| Random Forest | OOB si disponible, stabilité seed, importance permutation, écart train-val | CV | métriques tâche + temps |
| Boosting | early stopping, learning curves, tuning sous budget, calibration | CV/validation séparée | métriques tâche |
| SVM/SVR | scaling, C/gamma, vecteurs support, calibration | CV | métriques tâche |
| KNN | scaling, k, distance, densité, sensibilité | CV | métriques tâche |
| Naive Bayes | adéquation distribution/variante, calibration | CV stratifiée | macro-F1, PR-AUC, log-loss |
| MLP | courbes loss, early stopping, seeds, gradients/NaN | validation dédiée/CV | métriques tâche |
| K-Means | elbow, silhouette, stabilité, profils | pas de cible ; validation métier | silhouette, inertie |
| DBSCAN | k-distance, epsilon/MinPts, taux bruit, stabilité | pas de cible | silhouette si définie, cohérence |
| Hiérarchique | dendrogramme, linkage, stabilité, silhouette | pas de cible | silhouette |
| PCA | variance expliquée, reconstruction, stabilité | fit sur train | EVR, reconstruction error |
| Isolation Forest | contamination, distribution scores, revue des cas, stabilité | labels si disponibles, sinon revue experte | précision/rappel sur labels, taux alertes |

## 2. Métriques classification — formules

Pour TP, TN, FP, FN :

\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
\]
\[
Precision=\frac{TP}{TP+FP},\quad Recall=\frac{TP}{TP+FN}
\]
\[
F1=2\frac{Precision\cdot Recall}{Precision+Recall}
\]
\[
Specificity=\frac{TN}{TN+FP}
\]
Balanced Accuracy binaire :
\[
BA=\frac{Recall+Specificity}{2}
\]
Macro-F1 = moyenne arithmétique des F1 calculés classe par classe. ROC-AUC mesure l'aire sous la courbe TPR vs FPR ; PR-AUC l'aire précision-rappel.

**Précaution :** accuracy seule peut être trompeuse avec classe rare. E1 recommande macro-F1, balanced accuracy et AUC-PR en cas de déséquilibre.

## 3. Métriques régression — formules

\[
MAE=\frac1n\sum_i|y_i-\hat y_i|
\]
\[
MSE=\frac1n\sum_i(y_i-\hat y_i)^2,\quad RMSE=\sqrt{MSE}
\]
\[
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
\]

MAE est plus robuste aux grandes erreurs que MSE/RMSE ; RMSE pénalise davantage les grosses erreurs ; R² peut être négatif sur un jeu test et n'est pas une erreur en unité métier. Le rapport E1 ne fixe pas de seuil universel pour ces métriques.

## 4. Diagnostics régression

- Résidus \(e_i=y_i-\hat y_i\).
- Résidus vs valeurs ajustées : motif courbe → non-linéarité possible ; éventail → variance non constante possible.
- Q-Q plot / Shapiro-Wilk : examine la normalité des résidus, non celle des variables explicatives. Shapiro devient hypersensible lorsque n est grand ; SciPy signale une p-value approximative au-delà de 5000.
- VIF : détecte multicolinéarité des prédicteurs, pas une « mauvaise corrélation » avec la cible.
- Durbin-Watson : autocorrélation de premier ordre des résidus, surtout si l'ordre temporel a un sens.
- Breusch-Pagan/White : tests d'hétéroscédasticité [COMPLÉMENT-TECHNIQUE].
- Leverage/Cook : observations influentes [COMPLÉMENT-TECHNIQUE].

Un p-value faible indique une incompatibilité avec l'hypothèse nulle selon le test ; il ne dit pas automatiquement si le modèle est inutilisable. Rapporter taille d'effet, graphique, n et contexte.

## 5. Diagnostics classification

- Matrice de confusion par classe et seuil.
- ROC-AUC pour classement global ; PR-AUC lorsque classe positive rare.
- Calibration : Brier score \(=\frac1n\sum_i(p_i-y_i)^2\) en binaire ; reliability diagram.
- Seuil de décision : choisir selon coût FP/FN, capacité opérationnelle et validation ; 0.5 n'est pas universel.
- StratifiedKFold lorsque la classification et la taille des classes le permettent.
- Courbes d'apprentissage pour diagnostiquer manque de données/biais/variance.
- Vérifier les performances par sous-groupe lorsque pertinent.

## 6. Tests de robustesse communs

1. Variance entre plis : moyenne et écart-type des scores.
2. Plusieurs seeds : stabilité des scores et des paramètres.
3. Sensibilité aux outliers et valeurs manquantes.
4. Sensibilité au choix du seuil de classification.
5. Performance par sous-groupe.
6. Contrôle du schéma et des catégories inconnues.
7. Test de dérive si données de production disponibles (extension).
8. Vérification du temps d'entraînement/inférence, RAM/VRAM et taille du modèle.
9. Comparaison à une baseline naïve.
10. Réexécution avec mêmes versions, seed, split et configuration.

## 7. Test de fuite et scores anormalement élevés

E1 propose AUC ou accuracy >0.95 comme alerte d'audit **[HEURISTIQUE]**, non comme preuve de fuite. Vérifier :
- variable dérivée de la cible ou disponible seulement après l'événement ;
- doublons ou quasi-doublons train/test ;
- split par groupe incorrect ;
- split temporel inversé ;
- preprocessing fit avant split ;
- target encoding non cross-fitté ;
- tuning répété sur le test final.

## 8. Conditions de validité et limites des tests

- Les tests statistiques supposent des conditions spécifiques ; les vérifier avant de lire la p-value.
- Avec n très grand, effets triviaux peuvent être significatifs.
- Avec n petit, puissance insuffisante et estimations instables.
- Multiples tests : contrôler le risque de faux positifs (Bonferroni ou Benjamini-Hochberg).
- Les diagnostics complètent la validation prédictive, ils ne la remplacent pas.
