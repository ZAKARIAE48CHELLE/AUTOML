# E1-05 — Algorithmes de prétraitement

**Source :** rapport E1, sections 3.9, 4 et 5.

## Imputation
- Moyenne : colonnes numériques peu asymétriques.
- Médiane : numérique asymétrique ou sensible aux extrêmes.
- Mode : catégoriel.
- Imputation itérative/MICE : exploite les relations multivariées ; `IterativeImputer` de scikit-learn est une variante à imputation unique, pas le processus complet d'imputations multiples.
- KNN : moyenne des k plus proches voisins du train ; dépend de l'échelle et de la distance.
- Test Little : alerte sur MCAR, jamais décision automatique.

## Scaling
Standard :
\[
z=(x-\mu_{train})/\sigma_{train}
\]
Min-Max :
\[
x'=(x-\min_{train})/(\max_{train}-\min_{train})
\]
Robuste :
\[
x'=(x-\tilde x_{train})/IQR_{train}
\]
Les paramètres sont fit sur train seulement.

## Transformations de puissance
Box-Cox exige \(y>0\) :
\[
y^{(\lambda)}=(y^\lambda-1)/\lambda,\ \lambda\ne0;\quad \ln y,\ \lambda=0
\]
Yeo-Johnson accepte les valeurs nulles et négatives ; utiliser la formule par morceaux de la section 3.9 du rapport E1. Le paramètre lambda est appris sur train.

## Encodage
- One-hot : catégories observées au fit ; E1 indique vecteur nul pour modalité inconnue.
- Frequency encoding : \(x\mapsto n_c/n_{train}\).
- Target encoding lissé : distinguer formule logistique de Micci-Barreca et lissage additif Beta-Binomial.
- CatBoost ordered statistics : utilise seulement les observations précédentes dans une permutation.

Le target encoding doit être cross-fitté/hors-pli sur train pour empêcher qu'une observation utilise sa propre cible. Le TargetEncoder scikit-learn possède son propre cross-fitting et son lissage empirique-bayésien ; il ne faut pas le présenter comme identique à toutes les formules E1.

## Sélection et importance
- Seuil de variance : retirer une colonne si Var(x)<epsilon, après validation de la configuration.
- Importance par permutation : calculer sur validation, pas train.
\[
MR(f)=e_{\mathrm{permuté}}(f)/e_{\mathrm{origine}}(f)
\]
MR proche de 1 indique une faible dépendance selon cette mesure. La colinéarité peut masquer l'importance ; envisager permutation par blocs et croiser avec VIF.
