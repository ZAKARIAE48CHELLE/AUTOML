# 06 — Prétraitement : formules, ajustement et encodage

## 1. Règle absolue : fit sur train uniquement

Le découpage est défini avant tout prétraitement appris. Pour chaque pli :
1. séparer train et validation/test ;
2. ajuster (`fit`) les estimateurs uniquement sur le train ;
3. appliquer (`transform`) les paramètres appris aux ensembles de validation/test sans les recalculer.

Le test final ne doit jamais influencer moyenne, écart-type, médiane, min/max, catégories, sélection de variables ou hyperparamètres.

## 2. Standardisation

\[
z=\frac{x-\mu_{\mathrm{train}}}{\sigma_{\mathrm{train}}}
\]

\(\mu_{\mathrm{train}}\) et \(\sigma_{\mathrm{train}}\) sont calculés sur le train. Pour \(\sigma=0\), la colonne est constante : appliquer le comportement documenté du transformateur (souvent sortie nulle) et émettre une alerte.

## 3. Min-Max

\[
x'=\frac{x-\min_{\mathrm{train}}}
{\max_{\mathrm{train}}-\min_{\mathrm{train}}}
\]

Les min/max viennent du train. Si min=max, traiter la colonne constante explicitement. Des valeurs de validation/test peuvent sortir de [0,1] ; ne pas les re-normaliser indépendamment.

## 4. Mise à l'échelle robuste

\[
x'=\frac{x-\tilde{x}_{\mathrm{train}}}{IQR_{\mathrm{train}}}
\]

La médiane et l'IQR sont appris sur train. Si IQR nul, gérer explicitement la colonne constante ou quasi constante.

## 5. Box-Cox

Pour \(y>0\) :
\[
y^{(\lambda)}=
\begin{cases}
\dfrac{y^\lambda-1}{\lambda},&\lambda\neq0\\
\ln y,&\lambda=0
\end{cases}
\]

Le paramètre optimal est estimé sur le train par :
\[
\hat{\lambda}=\arg\max_\lambda
\left[-\frac n2\ln\hat{\sigma}^2(\lambda)
+(\lambda-1)\sum_{i=1}^{n}\ln y_i\right]
\]

La positivité stricte est nécessaire. Ne pas appliquer directement à des valeurs nulles/négatives.

## 6. Yeo-Johnson

Cette transformation accepte les valeurs positives, nulles et négatives :

\[
\psi(\lambda,y)=
\begin{cases}
\frac{(y+1)^\lambda-1}{\lambda},&y\geq0,\lambda\neq0\\
\ln(y+1),&y\geq0,\lambda=0\\
-\frac{(1-y)^{2-\lambda}-1}{2-\lambda},&y<0,\lambda\neq2\\
-\ln(1-y),&y<0,\lambda=2
\end{cases}
\]

Le paramètre doit être appris sur train uniquement. Le rapport E1 la propose comme option pour asymétrie marquée, notamment pour modèles linéaires ou à distance ; les modèles à arbres n'exigent pas la normalité.

## 7. Encodage one-hot

Créer une colonne indicatrice par modalité connue au fit. Les modalités inconnues à l'inférence doivent suivre une politique explicite ; le rapport E1 mentionne le vecteur nul comme convention possible.

## 8. Encodage fréquentiel

E1 indique la transformation :
\[
x\mapsto \frac{n_c}{n_{\mathrm{train}}}
\]
où \(n_c\) est le nombre d'occurrences de la modalité dans le train. Les fréquences sont apprises sur train et réutilisées ensuite. Prévoir un comportement pour modalité inconnue.

## 9. Target encoding lissé

Pour une modalité \(x\), avec \(n_x\) occurrences, somme de cible \(n_xY\), moyenne a priori \(P_{\mathrm{prior}}\) :
\[
S_x=\lambda(n_x)\frac{n_xY}{n_x}
+(1-\lambda(n_x))P_{\mathrm{prior}}
\]
\[
\lambda(n_x)=\frac{1}{1+e^{-(n_x-k)/f}}
\]

C'est la forme logistique de Micci-Barreca présentée dans E1. Les paramètres \(k,f\) gouvernent la transition du poids.

### Lissage additif / interprétation bayésienne

Pour cible binaire et a priori Beta :
\[
\alpha=mP_{\mathrm{prior}},\qquad
\beta=m(1-P_{\mathrm{prior}})
\]
La moyenne a posteriori :
\[
\frac{n_xY+mP_{\mathrm{prior}}}{n_x+m}
=\lambda(n_x)\frac{n_xY}{n_x}
+(1-\lambda(n_x))P_{\mathrm{prior}}
\]
avec :
\[
\lambda(n_x)=\frac{n_x}{n_x+m}
\]

E1 propose de retenir cette forme additive, sous validation de l'équipe. Elle ne doit pas être confondue avec la formule logistique de Micci-Barreca ni avec le lissage empirique-bayésien interne d'une bibliothèque.

**Prévention de fuite obligatoire :** le target encoding doit être calculé hors-pli/cross-fitted pour les données d'entraînement. E1 indique que le `TargetEncoder` scikit-learn effectue son propre cross-fitting dans `fit_transform`, avec un lissage différent.

## 10. Encodage ordonné de type CatBoost

Pour une permutation aléatoire \(\sigma\) :
\[
\hat{x}_{i,k}=
\frac{
\sum_{j<i}\mathbf{1}[x_{\sigma_j,k}=x_{\sigma_i,k}]Y_{\sigma_j}+aP
}{
\sum_{j<i}\mathbf{1}[x_{\sigma_j,k}=x_{\sigma_i,k}]+a
}
\]

Seules les observations précédentes dans la permutation contribuent. \(a\) est le paramètre de lissage et \(P\) la moyenne a priori. Cette construction réduit la fuite de cible par comparaison à un calcul utilisant toutes les lignes.

## 11. Sélection de variables et importance par permutation

Le rapport E1 définit la model reliance :
\[
MR(f)=\frac{e_{\mathrm{permuté}}(f)}
{e_{\mathrm{origine}}(f)}
\]

E1 recommande de calculer l'importance sur validation, pas sur entraînement. Une colinéarité peut masquer l'importance ; croiser avec VIF et envisager permutation par blocs. Un MR proche de 1 indique une faible dépendance du modèle à la variable selon cette mesure. Aucun seuil de retrait universel n'est défini.

## 12. Pipeline sérialisable

Un pipeline doit contenir :
- ordre des transformations ;
- paramètres appris ;
- colonnes attendues et types ;
- politique de valeurs inconnues ;
- versions de bibliothèques ;
- seed si applicable ;
- référence au dataset/version ;
- preuve que `fit` n'a utilisé que le train.

À l'inférence, réutiliser exactement les transformations apprises ; ne jamais réajuster le prétraitement sur les nouvelles données.
