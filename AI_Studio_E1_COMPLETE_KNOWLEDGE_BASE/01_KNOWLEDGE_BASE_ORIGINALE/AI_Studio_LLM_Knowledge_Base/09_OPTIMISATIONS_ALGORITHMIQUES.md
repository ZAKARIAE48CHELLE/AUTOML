# 09 — Optimisations algorithmiques et vérification numérique

Ce document synthétise la partie II du rapport E1. Les temps mesurés sont indicatifs et doivent être reproduits sur la machine cible.

## 1. Welford : moyenne et variance en une passe

Mise à jour en flux :
\[
n\leftarrow n+1,\quad \delta=x-\mu
\]
\[
\mu\leftarrow\mu+\frac{\delta}{n}
\]
\[
M_2\leftarrow M_2+\delta(x-\mu)
\]

Variance échantillonnale :
\[
s^2=\frac{M_2}{n-1}
\]

Cette méthode évite l'annulation catastrophique de la formule naïve :
\[
E[X^2]-E[X]^2
\]

## 2. Fusion de deux blocs : Chan/Pébay

Pour deux blocs A et B :
\[
n=n_A+n_B,\qquad \delta=\mu_B-\mu_A
\]
\[
\mu=\mu_A+\delta\frac{n_B}{n}
\]
\[
M_2=M_{2,A}+M_{2,B}+\delta^2\frac{n_An_B}{n}
\]
\[
M_3=M_{3,A}+M_{3,B}
+\delta^3\frac{n_An_B(n_A-n_B)}{n^2}
+3\delta\frac{n_AM_{2,B}-n_BM_{2,A}}{n}
\]
\[
\begin{aligned}
M_4={}&M_{4,A}+M_{4,B}
+\delta^4\frac{n_An_B(n_A^2-n_An_B+n_B^2)}{n^3}\\
&+6\delta^2\frac{n_A^2M_{2,B}+n_B^2M_{2,A}}{n^2}
+4\delta\frac{n_AM_{3,B}-n_BM_{3,A}}{n}
\end{aligned}
\]

Puis \(m_k=M_k/n\), \(s^2=M_2/(n-1)\), et calculer \(G_1,G_2\) selon les formules E1. Cela permet un profilage exact par morceaux et parallélisable, sous réserve de précision numérique.

## 3. Corrélations par algèbre matricielle

Soit \(Z\) la matrice des prédicteurs centrés-réduits avec écart-type calculé avec \(n-1\) :
\[
R=\frac{Z^\top Z}{n-1}
\]
Coût \(O(np^2)\), adapté aux bibliothèques BLAS.

## 4. VIF par inverse de corrélation

\[
VIF_j=(R^{-1})_{jj}
\]
Cette identité permet une inversion de matrice au lieu de \(p\) régressions séparées. Si \(R\) est singulière ou mal conditionnée, les VIF peuvent être infinis/instables ; E1 mentionne un seuil de conditionnement \(10^{12}\) pour signaler les colinéarités exactes.

## 5. Corrélations de rang

- Spearman : Pearson sur les rangs, coût dominé par le tri \(O(n\log n)\).
- Kendall tau-b : E1 indique que l'implémentation SciPy utilise un arbre de Fenwick, coût \(O(n\log n)\), au lieu du parcours naïf \(O(n^2)\).

## 6. Quantiles : sélection ou tri

- Un seul rang (médiane/MAD) : `numpy.partition`, coût moyen \(O(n)\).
- Trois quantiles ou plus : un tri unique peut être plus efficace que plusieurs sélections.

E1 rapporte que, pour cinq millions de valeurs, la sélection est plus rapide pour la médiane seule, mais moins performante que le tri dans son benchmark pour trois quantiles. Mesurer sur l'environnement cible.

## 7. Échantillonnage borné — DKW/Massart

Inégalité :
\[
P\left(\sup_x|F_n(x)-F(x)|>\varepsilon\right)
\leq2e^{-2n\varepsilon^2}
\]

Pour garantir une erreur uniforme au plus \(\varepsilon\) avec probabilité au moins \(1-\delta\), il suffit de :
\[
n\geq\frac{\ln(2/\delta)}{2\varepsilon^2}
\]

Exemple E1 : \(\varepsilon=0.01\), \(\delta=0.05\), donc \(n=18\,445\).

La garantie porte sur la fonction de répartition, pas sur la représentation des catégories rares. E1 maintient exacts en flux les taux manquants, doublons, effectifs de classes, extrema et moments.

## 8. Mémoïsation par empreinte

Pour un nœud \(v\) d'un graphe de pipeline :
\[
h_v=SHA256(h_{\mathrm{parents}(v)},\theta_v,\mathrm{version\ du\ code}_v)
\]

Un résultat n'est recalculé que si son empreinte change. Une modification invalide uniquement les nœuds en aval.

## 9. Parallélisme — loi d'Amdahl

\[
S(P)=\left(\sigma+\frac{1-\sigma}{P}\right)^{-1}
\]
où \(\sigma\) est la fraction séquentielle et \(P\) le nombre d'unités de calcul. Mesurer la partie séquentielle avant d'ajouter des ressources.

## 10. Résultats de vérification rapportés par E1

Le prototype `verification_formules.py` confronte des formules à NumPy, SciPy et scikit-learn. Le rapport annonce plus de 40 contrôles :
- \(G_1,G_2\) : identiques à SciPy avec `bias=False` ;
- quantiles type 7 et 8 : écart maximal \(\leq1.1\times10^{-15}\) ;
- poids de classes : identiques à scikit-learn ;
- VIF matrice inverse vs régressions : écart maximal \(5.3\times10^{-14}\) ;
- corrélations matricielles : écart maximal \(1.2\times10^{-14}\) ;
- fusion des moments : écart relatif maximal rapporté \(1.6\times10^{-11}\) ;
- Welford : écart relatif \(6.9\times10^{-12}\) ;
- Box-Cox : écart sur \(\hat\lambda\) de \(1.3\times10^{-7}\) ;
- lissage additif : écart \(1.1\times10^{-16}\) avec la référence annoncée.

`verification_complements.py` vérifie par simulation les probabilités de doublons, l'allocation Hamilton et DKW. Le script lit `verif_resultats.json`, produit par le script principal ; il doit donc être exécuté après celui-ci dans le même répertoire de travail.

## 11. Réserve sur les benchmarks

Le rapport E1 rapporte notamment des accélérations d'environ 1100× pour VIF, 37× pour corrélations, 240× pour Kendall et 2.9× pour médiane dans son environnement de prototypage. Ces valeurs sont indicatives, issues de données synthétiques et d'implémentations de base comparatives. Elles ne doivent pas être annoncées comme garanties de la plateforme.
