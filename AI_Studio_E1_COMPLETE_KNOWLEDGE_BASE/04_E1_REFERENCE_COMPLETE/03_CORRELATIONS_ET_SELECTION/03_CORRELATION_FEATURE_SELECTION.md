# Corrélation, associations, redondance et sélection des variables

**Source :** rapport E1 §3.5, §10.3–10.4, §11.2–11.3 ; compléments identifiés.

## 1. Avant de calculer : définir les rôles

Séparer :
- variables explicatives \(X\) ;
- cible \(y\) ;
- identifiants ;
- dates ;
- groupes ;
- variables postérieures à l'événement.

Ne jamais inclure l'identifiant technique dans une matrice de corrélation sans raison. Évaluer la relation avec la cible uniquement sur les données autorisées, sans utiliser le test final pour sélectionner les features.

## 2. Quelle association choisir ?

| Variable A | Variable B | Méthode | Ce qu'elle mesure |
|---|---|---|---|
| Numérique | Numérique | Pearson | relation linéaire |
| Numérique | Numérique | Spearman | relation monotone via rangs |
| Numérique | Numérique ordinale/avec ex-aequo | Kendall tau-b | concordance de rang |
| Catégorielle | Catégorielle | V de Cramér corrigé | force d'association nominale |
| Numérique | Catégorielle | eta² | part de variance entre groupes |
| Numérique | cible numérique | MI regression | dépendance générale estimée |
| Numérique/catégorielle | cible classe | MI classification | dépendance générale estimée |
| Plusieurs numériques | entre prédicteurs | VIF | inflation variance par colinéarité |

## 3. Pearson

\[
r_{xy}=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}
{\sqrt{\sum_i(x_i-\bar x)^2\sum_i(y_i-\bar y)^2}}
\]

- \(r\in[-1,1]\), signe = direction, valeur absolue = force linéaire.
- Sensible aux outliers.
- \(r\approx0\) n'exclut pas une relation non linéaire.
- Test de significativité classique de Pearson suppose des observations indépendantes et, pour l'inférence exacte usuelle, une normalité bivariée.

## 4. Spearman et Kendall tau-b

Spearman :
\[
\rho_s=Pearson(rank(X),rank(Y))
\]
Mesure une relation monotone ; moins dépendante de l'échelle, mais les ex-aequo exigent une convention de rang.

Kendall :
\[
\tau_b=\frac{n_c-n_d}{\sqrt{(n_0-n_1)(n_0-n_2)}},
\quad n_0=\frac{n(n-1)}2
\]
\(n_c\), \(n_d\) : paires concordantes/discordantes ; \(n_1,n_2\) : ex-aequo sur X/Y. E1 utilise `scipy.stats.kendalltau(variant="b")`. Le calcul performant est en \(O(n\log n)\) dans l'implémentation SciPy décrite par E1.

## 5. Corrélation matricielle

Pour \(X\in\mathbb R^{n\times p}\), centrer-réduire chaque colonne avec écart-type échantillonnal :
\[
Z_{ij}=\frac{x_{ij}-\bar x_j}{s_j},\quad R=\frac{Z^\top Z}{n-1}
\]
La matrice \(R\) est symétrique, diagonale proche de 1 pour variables non constantes. Vérifier colonnes constantes, valeurs manquantes et paires avec faible effectif. Les associations catégorielles ne doivent pas être forcées dans Pearson.

## 6. V de Cramér corrigé de Bergsma

Construire table de contingence, calculer \(\chi^2\) sans correction de Yates si l'on suit la formule E1 :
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
E1 avertit que `scipy.stats.contingency.association(method="cramer")` n'applique pas la correction Bergsma. Une implémentation dédiée et un test unitaire sont nécessaires.

## 7. Eta carré

\[
\eta^2=\frac{SC_{inter}}{SC_{total}}
\]
Indique la proportion de variance de la variable numérique associée aux groupes. Dépend de la définition des groupes et ne donne pas une relation causale.

## 8. Information mutuelle

\[
I(X;Y)=\sum_{x,y}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}
\]
Pour variables continues, estimation non paramétrique nécessaire ; E1 décrit KSG k-NN et recommande de documenter k. `mutual_info_regression` et `mutual_info_classif` de scikit-learn sont des wrappers pratiques, mais leurs conventions et estimations ne doivent pas être présentées comme strictement identiques à tout estimateur KSG.

## 9. VIF — multicolinéarité

\[
VIF_j=\frac1{1-R_j^2}=(R^{-1})_{jj}
\]
où \(R_j^2\) vient de la régression du prédicteur j sur les autres prédicteurs.

E1 propose :
- VIF > 5 : attention [HEURISTIQUE] ;
- VIF > 10 : sévère [HEURISTIQUE] ;
- conditionnement de R > \(10^{12}\) : signaler singularité/mauvais conditionnement.

Calcul optimisé : une matrice de corrélation puis une inversion plutôt que p régressions séparées. Si matrice singulière, rapporter VIF infini/indéfini et variables colinéaires.

## 10. Comment décider après corrélation ?

1. Calculer associations compatibles avec les types.
2. Afficher coefficient, méthode, nombre d'observations utilisées, p-value si calculée et convention.
3. Repérer redondance entre prédicteurs ; ne pas supprimer sur le seul seuil.
4. Examiner lien avec la cible sans fuite.
5. Comparer importance permutation sur validation.
6. Vérifier VIF pour les modèles sensibles aux coefficients.
7. Pour arbres/boosting, la colinéarité peut affecter l'interprétation même si elle ne bloque pas nécessairement la prédiction.
8. Garder une décision de suppression/agrégation sous validation humaine.

## 11. Pièges fréquents

- Corrélation ≠ causalité.
- Pearson proche de zéro n'exclut pas dépendance non linéaire.
- Corrélation élevée entre features ≠ feature inutile dans tous les modèles.
- Corrélation faible avec y ≠ feature inutile en interaction.
- Corrélation calculée sur tout le dataset puis utilisée pour sélection avant split = fuite de sélection.
- V de Cramér non corrigé peut être biaisé pour tables à nombreuses modalités et petit n.
- Valeurs manquantes pairwise peuvent produire des matrices non cohérentes ; documenter la politique.
