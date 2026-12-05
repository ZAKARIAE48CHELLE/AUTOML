# 05 — Valeurs manquantes et valeurs extrêmes

## 1. Mécanismes de données manquantes

Selon la terminologie de Rubin :

- **MCAR** (Missing Completely At Random) : l'absence est indépendante des données observées et non observées.
- **MAR** (Missing At Random) : l'absence dépend de variables observées, conditionnellement à celles-ci.
- **MNAR** (Missing Not At Random) : l'absence dépend de la valeur non observée elle-même ou d'un mécanisme non expliqué par les données observées.

Ces mécanismes ne peuvent pas être identifiés de manière certaine par un simple taux de valeurs manquantes.

## 2. Taux manquant

Pour la colonne \(j\) :
\[
\tau_j=\frac1n\sum_{i=1}^{n}\mathbf{1}[x_{ij}\text{ manquant}]
\]

Toujours indiquer le nombre de valeurs absentes, le dénominateur et le pourcentage.

## 3. Test de Little

Le test de Little compare les moyennes observées dans chacun des \(L\) motifs de valeurs manquantes aux moyennes attendues sous MCAR :

\[
D^2=\sum_{\ell=1}^{L}N_\ell
(\bar{\mathbf y}_\ell-\hat{\boldsymbol\mu}_\ell)^\top
\hat{\boldsymbol\Sigma}_\ell^{-1}
(\bar{\mathbf y}_\ell-\hat{\boldsymbol\mu}_\ell)
\]

Sous \(H_0\) MCAR :
\[
D^2 \overset{H_0}{\longrightarrow}\chi^2_\nu,
\qquad
\nu=\sum_{\ell=1}^{L}p_\ell-p
\]

\(N_\ell\) : effectif du motif ; \(\bar{\mathbf y}_\ell\) : moyennes observées ; \(\hat{\boldsymbol\mu}_\ell,\hat{\boldsymbol\Sigma}_\ell\) : estimations EM restreintes aux variables observées dans le motif ; \(p_\ell\) : nombre de variables observées dans ce motif ; \(p\) : nombre total de variables.

Limites :
- suppose la normalité multivariée ;
- ne distingue pas MAR de MNAR ;
- peut rejeter pour des écarts triviaux lorsque \(n\) est grand ;
- un non-rejet ne prouve pas MCAR.

Le rapport indique que le test n'est pas directement disponible dans scikit-learn/SciPy et qu'une bibliothèque tierce ou une implémentation dédiée doit être validée.

## 4. Stratégies d'imputation

Choix à faire selon type, distribution, mécanisme plausible et relations entre variables :
- moyenne : simple, sensible aux valeurs extrêmes ;
- médiane : robuste à l'asymétrie et aux extrêmes ;
- mode : catégoriel ;
- indicateur de valeur manquante : utile si l'absence porte de l'information, à justifier ;
- KNN : moyenne des \(k\) voisins du train, sensible à l'échelle et au choix de distance ;
- imputation itérative/MICE : modélise chaque variable incomplète à partir des autres.

Le rapport E1 propose comme heuristique : entre 5 % et 40 %, médiane si \(|G_1|>1\), sinon moyenne ; MICE si fortes associations. Au-delà de 40 %, proposer éventuellement la suppression de colonne. Ces seuils sont `[H]`, configurables, et ne doivent jamais déclencher une suppression automatique.

E1 rappelle que `IterativeImputer` est une variante à imputation unique, pas l'ensemble complet des imputations multiples MICE.

## 5. Détecteurs de valeurs extrêmes

### Règle de Tukey / IQR
\[
IQR=Q_3-Q_1
\]
Alerte si :
\[
x<Q_1-1.5IQR\quad\text{ou}\quad x>Q_3+1.5IQR
\]

### Z-score classique
\[
z_i=\frac{x_i-\bar{x}}{s}
\]
Alerte indicative si \(|z_i|>3\).

### Z-score modifié basé sur MAD
\[
MAD=\operatorname{med}_i|x_i-\tilde{x}|
\]
\[
M_i=\frac{0.6745(x_i-\tilde{x})}{MAD}
\]
Alerte recommandée si \(|M_i|>3.5\).

Origine de la constante :
\[
0.6745\approx\Phi^{-1}(0.75)
\]
Pour une loi normale, \(MAD/0.6745\) estime \(\sigma\). L'inverse \(1/0.6745\approx1.4826\) est le facteur d'échelle normal de MAD.

Si \(MAD=0\), le score est indéfini : E1 propose un repli sur l'IQR. Le z-score modifié suppose une distribution à peu près symétrique ; une loi très asymétrique, par exemple log-normale, peut générer des faux positifs.

### Isolation Forest
\[
s(x,n)=2^{-\mathbb{E}[h(x)]/c(n)}
\]
où \(h(x)\) est la longueur du chemin d'isolation et \(c(n)\) la longueur moyenne d'un chemin pour un arbre de \(n\) observations. Le paramètre de contamination doit être choisi/configuré.

## 6. Règle de gouvernance

Les détecteurs produisent des alertes. Ils ne suppriment jamais automatiquement des observations. Les valeurs extrêmes peuvent être des erreurs, des cas rares valides ou le phénomène que le modèle doit apprendre.

Actions possibles après validation :
- corriger une erreur source ;
- conserver ;
- transformer ;
- plafonner (winsorisation) ;
- exclure avec justification documentée.

## 7. Règles E1 proposées

- taux manquant > 40 % : proposer une revue/suppression de colonne `[H]` ;
- 5–40 % : proposer une stratégie d'imputation `[H]` ;
- Little significatif \(p<0.05\) : envisager imputation conditionnelle, pas suppression mécanique de lignes ;
- Little non significatif : suppression de lignes éventuellement envisageable, jamais automatique ;
- Tukey ou \(|M_i|>3.5\) : alerte `[R]`.

Le LLM doit rappeler qu'un test de Little non significatif ne démontre pas MCAR et que MICE repose généralement sur une hypothèse MAR, pas MNAR.
