# 04 — Analyse exploratoire et statistiques

Ce document reprend les conventions mathématiques du rapport E1. Toute convention logicielle doit être affichée dans le rapport utilisateur.

## 1. Notation

- \(n\) : nombre d'observations.
- \(p\) : nombre de colonnes.
- \(K\) : nombre de classes.
- \(n_k\) : effectif de la classe \(k\).
- \(x_{(i)}\) : i-ème statistique d'ordre.
- \(\bar{x}\) : moyenne.
- \(\tilde{x}\) : médiane.
- \(s\) : écart-type.

## 2. Moments et dispersion

Moment centré d'ordre \(k\) :
\[
m_k=\frac{1}{n}\sum_{i=1}^{n}(x_i-\bar{x})^k
\]

Variance empirique :
\[
s^2=\frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar{x})^2
\]

L'écart-type est \(s=\sqrt{s^2}\). Distinguer variance population (dénominateur \(n\)) et variance échantillonnale (dénominateur \(n-1\)).

## 3. Asymétrie et aplatissement — Type 2

Conventions de Joanes & Gill reprises par E1 :

\[
G_1=\frac{\sqrt{n(n-1)}}{n-2}\frac{m_3}{m_2^{3/2}}
\]

\[
G_2=\frac{n-1}{(n-2)(n-3)}
\left[(n+1)\frac{m_4}{m_2^2}-3(n-1)\right],\quad n>3
\]

- \(G_1>0\) : queue à droite ; \(G_1<0\) : queue à gauche.
- \(G_2\) est l'aplatissement en excès : zéro pour la normalité théorique.
- E1 demande de forcer `scipy.stats.skew(..., bias=False)` et `kurtosis(..., bias=False)` pour correspondre à cette convention.
- Le rapport indique que \(G_1\) est instable pour \(n<50\) et propose \(|G_1|>1\) comme alerte d'asymétrie forte `[H]`.

Ne pas affirmer qu'une distribution doit être normale pour entraîner un modèle à arbres.

## 4. Quantiles

E1 propose le type 7, cohérent avec NumPy `method='linear'` et pandas, et signale le type 8 comme alternative recommandée par Hyndman & Fan.

Type 7 :
\[
h=(n-1)p+1,\quad j=\lfloor h\rfloor,\quad \gamma=h-j
\]
\[
Q(p)=(1-\gamma)X_{(j)}+\gamma X_{(j+1)}
\]

Type 8 :
\[
h=(n+\tfrac13)p+\tfrac13
\]
avec la même interpolation entre statistiques d'ordre adjacentes.

Le rapport propose le type 7 pour cohérence logicielle, sous réserve de validation collective. Toujours déclarer le type dans les résultats. Les indices ci-dessus sont en convention mathématique commençant à 1.

## 5. Entropie normalisée d'une variable catégorielle

Avec \(p_k\) la fréquence relative de la modalité \(k\) et \(K\) modalités :

\[
H_{\mathrm{norm}}=-\frac{1}{\ln K}\sum_{k=1}^{K}p_k\ln p_k
\]

Convention \(0\ln0=0\). Pour \(K>1\), \(0\leq H_{\mathrm{norm}}\leq1\). Valeur 1 lorsque les modalités sont équiprobables. Pour \(K=1\), traiter explicitement le cas dégénéré.

## 6. Déséquilibre de classes

\[
p_k=\frac{n_k}{n},\qquad IR=\frac{n_{\max}}{n_{\min}}
\]

\[
w_k=\frac{n}{K n_k}
\]

Ces poids correspondent à `compute_class_weight('balanced')` pour les classes présentes.

Seuils E1 proposés `[H]` :
- \(IR\geq3\) : attention ;
- \(IR\geq10\) : déséquilibre sévère ;
- \(H_{\mathrm{norm}}<0.8\) : alerte complémentaire.

Pistes : stratification, `class_weight`, macro-F1, balanced accuracy et AUC-PR. Le choix dépend de l'objectif métier et du coût des erreurs.

## 7. Associations entre variables

Choisir la mesure selon les types :

| Couple | Mesure |
|---|---|
| Numérique-numérique | Pearson (linéaire), Spearman (monotone), Kendall \(\tau_b\) |
| Catégoriel-catégoriel | V de Cramér corrigé |
| Numérique-catégoriel | \(\eta^2\) |
| Tous types | Information mutuelle |
| Multicolinéarité | VIF |

### Pearson
\[
r=\frac{\sum_i(x_i-\bar{x})(y_i-\bar{y})}
{\sqrt{\sum_i(x_i-\bar{x})^2\sum_i(y_i-\bar{y})^2}}
\]

### Spearman
\[
\rho=r(\operatorname{rang}(X),\operatorname{rang}(Y))
\]

### Kendall tau-b
\[
\tau_b=\frac{n_c-n_d}{\sqrt{(n_0-n_1)(n_0-n_2)}},
\qquad n_0=\frac{n(n-1)}{2}
\]
où \(n_c,n_d\) sont les paires concordantes/discordantes ; \(n_1,n_2\) comptent les ex-aequo sur X et Y selon la convention de Kendall.

### Rapport de corrélation
\[
\eta^2=\frac{SC_{\mathrm{inter}}}{SC_{\mathrm{total}}}
\]

### V de Cramér corrigé de Bergsma
Pour un tableau de contingence à \(r\) lignes et \(c\) colonnes :
\[
\phi^2=\frac{\chi^2}{n}
\]
\[
\tilde{\phi}^2=\max\left(0,\phi^2-\frac{(r-1)(c-1)}{n-1}\right)
\]
\[
\tilde r=r-\frac{(r-1)^2}{n-1},\qquad
\tilde c=c-\frac{(c-1)^2}{n-1}
\]
\[
\tilde V=\sqrt{\frac{\tilde{\phi}^2}{\min(\tilde r-1,\tilde c-1)}}
\]

E1 signale que `scipy.stats.contingency.association(method='cramer')` ne réalise pas cette correction de Bergsma : une implémentation dédiée et un test unitaire sont nécessaires.

### Information mutuelle KSG
\[
\widehat I(X;Y)=\psi(k)+\psi(n)
-\frac1n\sum_{i=1}^{n}
[\psi(n_x(i)+1)+\psi(n_y(i)+1)]
\]
où \(\psi\) est la fonction digamma et \(n_x(i),n_y(i)\) sont les comptes de voisins dans les projections selon la convention KSG. L'estimation dépend de \(k\), de la métrique et du type des variables ; elle peut être bruitée sur petits échantillons.

### VIF
\[
VIF_j=\frac{1}{1-R_j^2}
\]
où \(R_j^2\) est le coefficient de détermination de la régression de la variable \(j\) sur les autres prédicteurs.

Seuils E1 `[H]` : VIF > 5 attention ; > 10 sévère ; \(\tilde V\geq0.5\) redondance forte.

## 8. Tests statistiques

### Shapiro-Wilk
\[
W=\frac{\left(\sum_{i=1}^{n}a_i x_{(i)}\right)^2}
{\sum_{i=1}^{n}(x_i-\bar{x})^2}
\]
Les \(a_i\) sont des constantes liées aux statistiques d'ordre d'une loi normale. Le test examine la compatibilité avec la normalité, pas la qualité générale des données. E1 note que la p-value SciPy est approximative au-delà de 5000 observations et que le test devient hypersensible pour grands \(n\). Croiser avec Q-Q plot et asymétrie.

### Kruskal-Wallis et epsilon carré
\[
\varepsilon^2=\frac{H}{n-1}
\]
où \(H\) est la statistique de Kruskal-Wallis. Le rapport donne cette formule comme taille d'effet.

### Cohen d et Hedges g
\[
d=\frac{M_1-M_2}{SD_{\mathrm{poolé}}}
\]
\[
g=d\left(1-\frac{3}{4(n_1+n_2)-9}\right)
\]
Le rapport cite les repères conventionnels 0.2 / 0.5 / 0.8, à interpréter dans le contexte.

Seuil de test proposé : \(\alpha=0.05\). Pour plusieurs tests, appliquer une correction :
- Bonferroni : \(\alpha/m\).
- Benjamini-Hochberg : trier les p-values et rejeter \(H_{(i)}\) si \(p_{(i)}\leq(i/m)q\).

## 9. Formules complémentaires E1

Khi-deux :
\[
\chi^2=\sum\frac{(O-E)^2}{E},\quad \nu=(r-1)(c-1)
\]

ANOVA :
\[
F=\frac{SC_{\mathrm{inter}}/(k-1)}{SC_{\mathrm{intra}}/(n-k)}
\]

Kruskal-Wallis :
\[
H=\frac{12}{n(n+1)}\sum_g\frac{R_g^2}{n_g}-3(n+1)
\]
où \(R_g\) est la somme des rangs du groupe \(g\).

Le rapport précise que les formules complémentaires de sa section 4 restent à sourcer.

## 10. Règles de prudence pour le LLM

- Une corrélation élevée n'établit pas une causalité.
- Une p-value ne mesure pas la taille de l'effet.
- Les seuils E1 sont des alertes configurables, pas des décisions automatiques.
- Choisir une statistique selon les types, distributions, taille d'échantillon et objectif.
- Signaler les hypothèses des tests et les problèmes de petits effectifs.
