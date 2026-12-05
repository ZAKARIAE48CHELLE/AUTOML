# E1-01 — Profilage exact et statistiques en flux

**Source :** rapport E1, sections 3.1–3.2 et 11.1.  
**Algorithmes :** taux de valeurs manquantes, Welford, fusion Chan/Pébay, quantiles type 7/8.

## Objectif
Produire un profil descriptif reproductible, même lorsque le fichier dépasse la mémoire disponible.

## Taux de valeurs manquantes
\[
\tau_j=\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}[x_{ij}\text{ manquant}]
\]
Calcul exact par compteur : `missing_count / row_count`. La convention des valeurs manquantes doit être définie à l'ingestion.

## Welford — moyenne et variance en une passe
Pour chaque valeur \(x\) :
\[
n\leftarrow n+1,\quad \delta=x-\mu,\quad
\mu\leftarrow\mu+\frac{\delta}{n}
\]
\[
M_2\leftarrow M_2+\delta(x-\mu),\quad s^2=\frac{M_2}{n-1}
\]
Cette mise à jour évite l'annulation catastrophique de \(E[X^2]-E[X]^2\).

## Fusion de blocs
Pour les blocs A et B, \(\delta=\mu_B-\mu_A,\ n=n_A+n_B\) :
\[
\mu=\mu_A+\delta\frac{n_B}{n}
\]
\[
M_2=M_{2,A}+M_{2,B}+\delta^2\frac{n_An_B}{n}
\]
Les moments d'ordre 3 et 4 sont fusionnés par les formules Chan/Pébay implémentées dans `RunningMoments.merge`.

## Quantiles
- Type 7 : \(h=(n-1)p+1\), interpolation linéaire ; `numpy.quantile(method="linear")`.
- Type 8 : \(h=(n+\frac13)p+\frac13\) ; `numpy.quantile(method="median_unbiased")`.

E1 propose le type 7 pour compatibilité NumPy/pandas, à afficher dans chaque rapport et à valider collectivement.

## Choix algorithmique
- Une médiane ou un MAD : sélection `numpy.partition`, coût moyen \(O(n)\).
- Trois quantiles ou plus : tri unique, selon le benchmark E1.
- Les taux manquants, doublons, effectifs de classes, extrema et moments restent exacts en flux.
- Pour les statistiques par colonne : parallélisme de données, puis fusion des états.

## Sortie attendue
Dimensions, types, manquants, doublons, moyenne, variance, moments, quantiles et convention de calcul. Les statistiques sur échantillon doivent être clairement séparées des statistiques exactes.
