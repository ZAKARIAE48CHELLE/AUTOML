# AI Studio E1 — Jeux de données de test
Jeux synthétiques reproductibles (seed 20261204), non issus de données réelles.

1. `01_easy_linear_regression.csv` — régression linéaire exacte, données propres.
2. `02_easy_binary_classification.csv` — classification binaire propre.
3. `03_medium_missing_outliers.csv` — NaN, valeurs extrêmes, régression.
4. `04_medium_mixed_categorical.csv` — données numériques/catégorielles, cible binaire, NaN.
5. `05_medium_correlation_feature_selection.csv` — variables corrélées, signal faible, bruit.
6. `06_hard_imbalanced_classification.csv` — classe rare (fraude synthétique), métriques adaptées.
7. `07_hard_clustering.csv` — 3 groupes; `reference_cluster` est la vérité terrain, à exclure des features.
8. `08_hard_nonlinear_regression.csv` — relation non linéaire, bruit et outliers.
9. `09_hard_time_series.csv` — tendance/saisonnalité; split chronologique obligatoire.
10. `10_stress_data_quality.csv` — feature constante, NaN, outliers et doublons.

Conseils : ne pas inclure la cible dans les features. Pour clustering, exclure `reference_cluster` des features. Pour série temporelle, ne pas mélanger aléatoirement les observations. Les métriques ML ne doivent pas être comparées à une valeur exacte unique; vérifier plutôt cohérence, stabilité et métriques.
