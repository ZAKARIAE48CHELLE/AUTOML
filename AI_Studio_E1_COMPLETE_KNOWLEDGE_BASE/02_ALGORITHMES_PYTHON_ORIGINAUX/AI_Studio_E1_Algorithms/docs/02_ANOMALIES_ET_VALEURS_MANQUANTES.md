# E1-02 — Valeurs manquantes et détection d'anomalies

**Source :** rapport E1, sections 3.1 et 3.3, section 5.  
**Algorithmes :** MCAR/MAR/MNAR, test de Little, Tukey, z-score, MAD modifié, Isolation Forest.

## Mécanismes
- MCAR : manque indépendant des données.
- MAR : manque expliqué par les variables observées.
- MNAR : manque dépendant d'une valeur non observée.

Le taux manquant ne permet pas, à lui seul, de déterminer le mécanisme.

## Test de Little
E1 présente une statistique \(D^2\) comparant les moyennes observées par motif aux valeurs attendues sous MCAR, avec une approximation \(\chi^2_\nu\). Hypothèses : normalité multivariée et estimation EM adaptée.
Limites : ne distingue pas MAR/MNAR ; non-rejet ne prouve pas MCAR ; puissance et taille d'échantillon influencent l'interprétation. E1 indique que SciPy/scikit-learn ne fournissent pas directement ce test : bibliothèque tierce à valider ou implémentation dédiée. Il n'est donc pas simulé dans ce paquet.

## Tukey
\[
IQR=Q_3-Q_1
\]
Alerte si \(x<Q_1-1.5IQR\) ou \(x>Q_3+1.5IQR\).

## Z-score
\[
z_i=\frac{x_i-\bar{x}}{s}
\]
Alerte indicative si \(|z_i|>3\). Sensible aux extrêmes et à l'asymétrie.

## Z-score modifié
\[
MAD=\operatorname{med}_i|x_i-\tilde{x}|,\quad
M_i=\frac{0.6745(x_i-\tilde{x})}{MAD}
\]
Alerte si \(|M_i|>3.5\). Si MAD=0, E1 demande un repli sur IQR. Sur une distribution très asymétrique, le MAD peut produire des faux positifs ; envisager une transformation ou IQR.

La constante \(0.6745=\Phi^{-1}(0.75)\). L'échelle robuste de sigma est \(MAD/0.6745\), facteur inverse environ 1.4826.

## Isolation Forest
\[
s(x,n)=2^{-\mathbb E[h(x)]/c(n)}
\]
Le score dépend de la longueur moyenne du chemin d'isolation. Définir `contamination`, seed et variables utilisées ; inspecter les alertes.

## Gouvernance
Les détecteurs signalent des lignes à examiner ; ils ne les suppriment jamais automatiquement. Les actions de plafonnement/exclusion sont soumises à l'utilisateur.
