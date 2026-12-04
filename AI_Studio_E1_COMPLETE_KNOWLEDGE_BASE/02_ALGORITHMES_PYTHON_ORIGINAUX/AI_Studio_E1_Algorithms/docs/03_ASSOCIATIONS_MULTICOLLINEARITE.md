# E1-03 — Associations, dépendances et multicolinéarité

**Source :** rapport E1, sections 3.5, 10.3 et 10.4, 11.2–11.3.

## Choisir la mesure par type
| Types | Méthode |
|---|---|
| Numérique-numérique linéaire | Pearson |
| Numérique-numérique monotone | Spearman |
| Rang avec ex-aequo | Kendall tau-b |
| Catégoriel-catégoriel | V de Cramér corrigé de Bergsma |
| Numérique-catégoriel | eta² |
| Dépendance générale | Information mutuelle |
| Multicolinéarité | VIF |

## Pearson / Spearman / Kendall
Pearson :
\[
r=\frac{\sum_i(x_i-\bar{x})(y_i-\bar{y})}
{\sqrt{\sum_i(x_i-\bar{x})^2\sum_i(y_i-\bar{y})^2}}
\]
Spearman est Pearson sur les rangs. Kendall tau-b compare les paires concordantes/discordantes et corrige les ex-aequo.

E1 indique que SciPy calcule Kendall tau-b avec un algorithme basé sur un arbre de Fenwick en \(O(n\log n)\), contre \(O(n^2)\) pour le parcours naïf.

## V de Cramér corrigé
Construire le tableau de contingence, calculer \(\chi^2\), puis :
\[
\phi^2=\chi^2/n,\quad
\tilde\phi^2=\max(0,\phi^2-\frac{(r-1)(c-1)}{n-1})
\]
\[
\tilde r=r-\frac{(r-1)^2}{n-1},\quad
\tilde c=c-\frac{(c-1)^2}{n-1}
\]
\[
\tilde V=\sqrt{\frac{\tilde\phi^2}{\min(\tilde r-1,\tilde c-1)}}
\]
**Piège E1 :** `scipy.stats.contingency.association(method="cramer")` ne réalise pas la correction de Bergsma. Le code du paquet implémente explicitement cette correction.

## Eta carré
\[
\eta^2=\frac{SC_{\mathrm{inter}}}{SC_{\mathrm{total}}}
\]
Part de variance numérique expliquée par les différences entre groupes.

## Information mutuelle
E1 cite l'estimateur KSG à k plus proches voisins. Les fonctions scikit-learn `mutual_info_regression` et `mutual_info_classif` sont des options pratiques ; documenter le paramètre k et la convention, car toutes les implémentations ne sont pas strictement identiques.

## VIF
\[
VIF_j=\frac1{1-R_j^2}=(R^{-1})_{jj}
\]
où R est la matrice de corrélation des prédicteurs. Calcul matriciel : \(R=Z^\top Z/(n-1)\), puis une inversion. E1 recommande de signaler les matrices mal conditionnées, avec seuil de conditionnement \(10^{12}\).

Seuils E1 : VIF>5 attention, >10 sévère ; \(\tilde V\ge0.5\) redondance forte. Ce sont des heuristiques `[H]`.
