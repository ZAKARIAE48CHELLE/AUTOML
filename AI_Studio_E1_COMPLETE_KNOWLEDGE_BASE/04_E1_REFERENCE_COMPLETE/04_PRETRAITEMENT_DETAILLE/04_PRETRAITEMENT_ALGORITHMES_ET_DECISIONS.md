# Prétraitement E1 — choix des algorithmes, formules et limites

## 1. Valeurs manquantes

Mécanismes MCAR/MAR/MNAR : distinguer le mécanisme avant de recommander un traitement. Le taux manquant seul ne permet pas de classer le mécanisme.

Taux colonne :
\[
\tau_j=\frac1n\sum_i\mathbf1[x_{ij}\text{ manquant}]
\]

| Situation | Méthode candidate | Risques |
|---|---|---|
| numérique, faible asymétrie | moyenne | sensible aux outliers |
| numérique, asymétrique/outliers | médiane | ignore structure multivariée |
| catégoriel | mode | modalité artificiellement dominante |
| relations multivariées fortes | IterativeImputer/MICE | coût, hypothèses, fuite si fit hors train |
| voisinage pertinent | KNN imputer | échelle/distance, coût |
| colonne très vide | proposer revue/suppression | information rare potentiellement importante |

E1 : >40 % manquant propose une revue/suppression ; 5–40 % propose imputation ; ces seuils sont [HEURISTIQUE], pas des seuils universels. Aucune suppression automatique.

Test de Little : alerte MCAR, non-rejet ne prouve pas MCAR ; ne distingue pas MAR/MNAR ; hypothèses de normalité multivariée. E1 ne le considère pas directement fourni par SciPy/scikit-learn.

## 2. Valeurs aberrantes

Tukey :
\[
IQR=Q_3-Q_1,\quad
x<Q_1-1.5IQR\ \lor\ x>Q_3+1.5IQR
\]
Z-score :
\[
z_i=(x_i-\bar x)/s,\quad |z_i|>3
\]
MAD modifié :
\[
MAD=med_i|x_i-\tilde x|,\quad M_i=0.6745(x_i-\tilde x)/MAD
\]
Alerte E1 : \(|M_i|>3.5\). Si MAD=0, repli IQR. Isolation Forest comme méthode multivariée.

Les alertes ne déclenchent pas la suppression automatique. Examiner erreurs de saisie, valeurs métier valides, asymétrie et robustesse.

## 3. Scaling

StandardScaler : \((x-\mu_{train})/\sigma_{train}\).  
MinMax : \((x-\min_{train})/(\max_{train}-\min_{train})\).  
Robust : \((x-\tilde x_{train})/IQR_{train}\).

Scaling important pour SVM, KNN, PCA, modèles linéaires régularisés et MLP ; moins nécessaire pour arbres/forêts/boosting. Toujours fit sur train seulement.

## 4. Transformations

Box-Cox, \(y>0\) :
\[
y^{(\lambda)}=\begin{cases}(y^\lambda-1)/\lambda&\lambda\ne0\\\ln y&\lambda=0\end{cases}
\]
Yeo-Johnson accepte valeurs négatives et nulles. E1 propose forte asymétrie \(|G_1|>1\) comme signal [HEURISTIQUE] pour modèles linéaires/à distance ; modèles à arbres n'exigent pas normalité.

## 5. Encodage

- One-hot : une colonne par modalité ; catégorie inconnue gérée explicitement.
- Ordinal : uniquement si ordre sémantique réel.
- Frequency : \(f(c)=n_c/n_{train}\).
- Target encoding lissé :
\[
S_c=\frac{n_c\bar y_c+mP_{prior}}{n_c+m}
=\lambda_c\bar y_c+(1-\lambda_c)P_{prior},\quad
\lambda_c=\frac{n_c}{n_c+m}
\]
Target encoding cross-fitté/hors-pli obligatoire pour le train. Pour catégories rares, smoothing élevé rapproche l'encodage du prior. Ne pas calculer les encodages avec les cibles de validation/test.

## 6. Sélection de variables

- variance faible : retirer uniquement après vérification du sens métier.
- corrélation/redondance : dépend du type, cf. document 03.
- VIF : modèles linéaires interprétables.
- importance permutation : calcul sur validation, jamais sur train uniquement.
- sélection supervisée : doit être refaite dans chaque pli de CV.
- target leakage : retirer ou bloquer les variables non disponibles au moment réel de prédiction.

## 7. Ordre d'exécution

1. Identifier types, ID, date, groupe et cible.
2. Définir split.
3. Construire `Pipeline`/`ColumnTransformer`.
4. Fit imputers/encoders/scalers/selector sur train du pli.
5. Transform validation/test.
6. Sauvegarder paramètres et empreinte du pipeline.
7. Recharger exactement le même pipeline pour l'inférence.
