# AI Studio — E1 Algorithm Pack

**Module :** E1 — Data Intelligence & Pipeline Engineering  
**Version :** 1.0  
**Basis :** Rapport E1 *Fondements mathématiques du module E1*, version 1.1, 12 novembre 2026.

Ce paquet complète les formules E1 par des implémentations Python de référence, des contrats d'utilisation, des tests et des règles de pipeline. Il est conçu pour aider l'équipe à construire le service déterministe de prétraitement/profilage, et pour alimenter la base RAG du LLM.

## Principe d'architecture

Le LLM ne calcule pas. Il appelle les services `profile_dataset`, `propose_preprocessing` et `validate_preprocessing`, puis explique les sorties en citant l'`EvidenceRef`. Les fonctions de ce paquet sont des briques de calcul candidates pour ces services.

**Règle non négociable :** définir le split avant tout prétraitement appris ; ajuster chaque estimateur uniquement sur le train de chaque pli ; appliquer ensuite les paramètres appris à validation/test.

## Arborescence

- `e1/profile.py` : profilage, Welford, moments, quantiles, taux manquants, score de complétude.
- `e1/outliers.py` : Tukey/IQR, z-score, MAD modifié, Isolation Forest.
- `e1/associations.py` : Pearson, Spearman, Kendall tau-b, V de Cramér corrigé de Bergsma, eta², information mutuelle, VIF matriciel.
- `e1/imbalance.py` : ratio de déséquilibre, entropie normalisée, poids équilibrés.
- `e1/splitting.py` : allocation stratifiée par plus grands restes, split groupé/chronologique, estimation du risque de fuite par doublons.
- `e1/leakage.py` : audit de doublons inter-ensembles et contrôles temporels/groupés.
- `e1/preprocessing.py` : transformations Box-Cox/Yeo-Johnson, encodage fréquentiel, target encoding lissé cross-fitté, pipelines sklearn.
- `e1/quality.py` : score de qualité pondéré harmonique.
- `e1/optimization.py` : DKW/Massart, coût de validation imbriquée, empreinte canonique SHA-256 et loi d'Amdahl.
- `docs/` : documentation détaillée par famille.
- `tests/` : tests unitaires minimaux.

## Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pytest -q
```

## Niveaux de preuve E1

- `[T]` : définition ou résultat établi.
- `[R]` : recommandation publiée.
- `[H]` : heuristique de projet à valider.

Les seuils E1 (missing >40 %, |G1|>1, VIF>5/10, IR≥3/10, entropie<0.8, cardinalité>100, score>0.95) sont configurables. Ils ne doivent pas être codés en dur ni déclencher automatiquement une suppression.

## Exemples rapides

```python
import pandas as pd
from e1.profile import profile_dataframe
from e1.outliers import modified_zscore_flags
from e1.imbalance import class_imbalance_report
from e1.splitting import stratified_counts_largest_remainder
from e1.preprocessing import build_tabular_preprocessor

df = pd.read_csv("dataset.csv")
profile = profile_dataframe(df)
flags = modified_zscore_flags(df["income"])
imbalance = class_imbalance_report(df["target"])

# Les ratios doivent être validés et adaptés à la taille des classes.
counts = stratified_counts_largest_remainder(df["target"], {"train": .70, "validation": .15})

# Définir le split AVANT fit_transform du prétraitement.
# X_train, X_val, X_test = ...
preprocessor = build_tabular_preprocessor(numeric_strategy="median")
X_train_ready = preprocessor.fit_transform(X_train)
X_val_ready = preprocessor.transform(X_val)
X_test_ready = preprocessor.transform(X_test)
```

## Limites importantes

1. `Little MCAR` n'est pas implémenté ici : le rapport E1 propose une bibliothèque tierce à valider ou une implémentation dédiée. Un non-rejet ne prouve pas MCAR.
2. L'estimateur KSG d'information mutuelle est délégué aux implémentations scikit-learn (`mutual_info_regression/classif`) ; les conventions ne sont pas exactement identiques à toutes les formulations KSG.
3. Le target encoding présenté ici est une variante cross-fittée de l'estimateur additif Beta-Binomial pour cible binaire. Il ne remplace pas automatiquement le `TargetEncoder` de scikit-learn ; les conventions doivent être documentées.
4. Les résultats du code doivent être validés contre les oracles NumPy/SciPy/scikit-learn et vos scripts de vérification E1 avant production.
5. Ce paquet n'est pas une API backend complète, ni une garantie de qualité universelle.

## Sources E1

Rapport E1, sections 3 à 13 :
- Formules et règles de décision : sections 3–6.
- Vérification : sections 7–8 et 12.
- Développements mathématiques : section 10.
- Optimisations : section 11.
- Plan d'intégration : section 13.

Les DOI de l'annexe E1 sont signalés dans le rapport comme devant être vérifiés avant diffusion.
