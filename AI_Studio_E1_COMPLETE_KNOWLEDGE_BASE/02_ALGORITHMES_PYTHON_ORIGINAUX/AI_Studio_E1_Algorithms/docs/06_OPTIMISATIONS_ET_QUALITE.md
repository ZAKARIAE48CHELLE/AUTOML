# E1-06 — Optimisations, échantillonnage et score qualité

**Source :** rapport E1, sections 3.13, 10–12.

## Profilage exact et streaming
Welford calcule moyenne/variance en une passe. Chan/Pébay fusionne les moments de blocs, jusqu'à l'ordre 4. Éviter la variance naïve \(E[X^2]-E[X]^2\), sujette à l'annulation catastrophique.

## Matrices
Corrélation :
\[
R=Z^\top Z/(n-1)
\]
VIF :
\[
VIF_j=(R^{-1})_{jj}
\]
Cette stratégie réduit le nombre de régressions indépendantes. Détecter les matrices singulières/mal conditionnées.

## Quantiles
- Un seul rang : `numpy.partition`, coût moyen \(O(n)\).
- Trois quantiles ou plus : tri unique selon le benchmark E1.

## DKW/Massart
\[
P(\sup_x|F_n(x)-F(x)|>\epsilon)\le2e^{-2n\epsilon^2}
\]
\[
n\ge\frac{\ln(2/\delta)}{2\epsilon^2}
\]
La garantie concerne la fonction de répartition, pas les catégories rares. Réserver l'échantillonnage aux graphiques et estimateurs coûteux ; conserver les compteurs et moments exacts en flux.

## Mémoïsation du pipeline
\[
h_v=SHA256(h_{\mathrm{parents}(v)},\theta_v,\mathrm{version\ du\ code}_v)
\]
Ne recalculer un nœud que si son empreinte change ; invalider uniquement les descendants.

## Loi d'Amdahl
\[
S(P)=\left(\sigma+\frac{1-\sigma}{P}\right)^{-1}
\]
Mesurer la part séquentielle avant d'augmenter le nombre de workers.

## Score qualité E1
\[
S_{comp}=1-\frac{N_{manq}}{np},\quad
S_{uniq}=1-\frac{N_{dup}}{n}
\]
\[
Q=\frac{\sum_iw_i}{\sum_iw_i/S_i}
\]
avec \(Q=0\) si une composante pondérée vaut 0. Les poids et la moyenne harmonique sont des choix de conception à valider ; \(S_{val}\) mesure les cellules conformes aux contraintes de type.
