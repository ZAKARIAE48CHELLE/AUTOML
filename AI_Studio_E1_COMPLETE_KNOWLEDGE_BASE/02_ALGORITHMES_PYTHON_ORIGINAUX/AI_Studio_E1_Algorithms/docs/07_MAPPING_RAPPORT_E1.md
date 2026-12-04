# Mapping du rapport E1 vers les implémentations

| Rapport E1 | Algorithme | Implémentation |
|---|---|---|
| §3.1 | taux manquants | `profile.missing_rate` |
| §3.1 | Little MCAR | spécification/documentation ; à implémenter et valider séparément |
| §3.2 | moments, asymétrie, kurtosis | `profile.RunningMoments` |
| §3.2 | quantiles type 7/8 | `profile.quantile_type7/type8` |
| §3.3 | Tukey, z-score, MAD | `outliers.*_flags` |
| §3.3 | Isolation Forest | `outliers.isolation_forest_flags` |
| §3.4 | IR, entropie, poids classes | `imbalance.class_imbalance_report` |
| §3.5 | Pearson/Spearman/Kendall | `associations.*` |
| §3.5 | V Cramér Bergsma | `associations.cramers_v_bergsma` |
| §3.5 | eta², MI, VIF | `associations.*` |
| §3.6 | Shapiro, Kruskal, Hedges g | à appeler via SciPy/statsmodels selon protocole ; pas de wrapper E1 spécifique ici |
| §3.7 | split stratifié/groupé/temps | `splitting.*` |
| §3.8 | doublons inter-splits | `leakage.duplicate_overlap` |
| §3.9 | scaling, Box-Cox, Yeo-Johnson | `preprocessing.*` |
| §3.9 | frequency/target encoding | `preprocessing.*` |
| §3.9 | importance permutation | `sklearn.inspection.permutation_importance`, sur validation |
| §3.13 | score qualité | `quality.*` |
| §10.7–10.9 | risque doublons, allocation, coût CV | `splitting.*`, `optimization.*` |
| §11.1 | Welford/Chan-Pébay | `profile.RunningMoments` |
| §11.2 | matrices corrélation/VIF | `associations.*` |
| §11.3 | rangs/Fenwick | SciPy `kendalltau(variant="b")` |
| §11.4 | sélection/tri quantiles | NumPy `partition` / `quantile` |
| §11.5 | DKW | `optimization.dkw_required_sample_size` |
| §11.6 | hash graphe pipeline | `optimization.canonical_pipeline_hash` |
| §11.7 | Amdahl | `optimization.amdahl_speedup` |

## Points non implémentés comme algorithme autonome
- Test de Little : E1 exige une bibliothèque tierce validée ou une implémentation dédiée.
- Estimateur KSG exact : utiliser un estimateur validé et documenter sa convention ; les wrappers sklearn sont une approximation pratique.
- Shapiro-Wilk, Kruskal-Wallis, Hedges g et correction Benjamini-Hochberg : bibliothèques de référence à appeler avec hypothèses et conventions explicites.
- MICE multiple complet : `IterativeImputer` n'est pas un moteur d'imputations multiples complet.
- Image perceptual hashing et augmentation image : hors MVP / branche extension.

Ne pas prétendre que ces éléments sont implémentés par ce paquet.
