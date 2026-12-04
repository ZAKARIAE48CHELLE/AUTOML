# Qualité des données, performance et optimisation E1

## 1. Dimensions de qualité

- complétude : proportion de cellules non manquantes ;
- unicité : absence de doublons ;
- validité : conformité aux types, domaines et contraintes ;
- cohérence : compatibilité entre colonnes et règles métier ;
- exactitude : correspondance avec la réalité, souvent impossible à vérifier sans référence externe ;
- fraîcheur : pertinence temporelle si dates disponibles.

E1 formalise :
\[
S_{comp}=1-\frac{N_{manq}}{np},\quad
S_{uniq}=1-\frac{N_{dup}}{n}
\]
et score harmonique pondéré :
\[
Q=\frac{\sum_iw_i}{\sum_iw_i/S_i}
\]
avec Q=0 si un composant pondéré est nul. Les poids et moyenne harmonique sont un choix de conception à valider. La mesure de validité doit être explicitement définie par contraintes.

## 2. Profilage efficace

- Welford : moyenne/variance stable en une passe.
- Chan/Pébay : fusion de blocs et moments supérieurs.
- Corrélation : produit matriciel \(Z^TZ/(n-1)\).
- VIF : inverse de R.
- Kendall tau-b : algorithme \(O(n\log n)\) via SciPy.
- Quantiles : sélection pour un seul rang, tri unique pour plusieurs quantiles.
- DKW/Massart pour taille d'échantillon :
\[
n\ge\frac{\ln(2/\delta)}{2\epsilon^2}
\]
La garantie DKW concerne la fonction de répartition empirique, pas la détection de catégories rares.

## 3. Parallélisme et cache

Statistiques indépendantes par colonne ; associations par paires ou produits matriciels ; paralléliser les blocs puis fusionner états. La loi d'Amdahl :
\[
Speedup(P)=\left(\sigma+\frac{1-\sigma}{P}\right)^{-1}
\]
Cache par empreinte de graphe :
\[
h_v=SHA256(h_{parents(v)},\theta_v,version\_code_v)
\]
N'invalider que les descendants du nœud modifié.

## 4. Qualité d'un résultat

Ne jamais réduire la qualité à un score unique. Afficher composantes, convention, nombre de lignes, colonnes concernées, alertes, seuils, provenance et limites.
