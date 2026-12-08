# Prétraitement dans AI Studio (E1 → E4 → E2)

## Où est le code
- Catalogue des étapes : packages/contracts/catalog.json (`preprocess_steps`), servi par E1 `GET /preprocessing/catalog`.
- Recommandation, validation, enregistrement et aperçu : service E1 (`services/e1-data-service/app/main.py`, routes `/preprocessing/*`).
- Exécution dans un workflow : nœud E4 `data.preprocess` (adaptateur `services/e4-studio-service/app/adapters.py`).
- Entraînement : E2 (`services/e2-training-service/app/engine/trainer.py`).

## Les étapes (type — colonnes acceptées — paramètres)
Nettoyage
- `impute_median` — int, float — remplace les valeurs manquantes par la médiane de la colonne (robuste aux valeurs extrêmes).
- `impute_mean` — int, float — remplace les manquants par la moyenne.
- `impute_most_frequent` — tous types — remplace les manquants par la modalité la plus fréquente.
- `drop_columns` — tous types — supprime les colonnes (identifiants, fuites de données). Supprimer la cible est refusé (PP_TARGET_DROPPED).
Encodage
- `onehot` — category, string, bool — une colonne 0/1 par modalité ; paramètre `max_categories` (les modalités rares au-delà sont regroupées). Augmente le nombre de colonnes d'environ (nombre de modalités − 1) par colonne.
- `ordinal` — category, string — remplace chaque modalité par un entier (ordre arbitraire : adapté aux arbres, moins aux modèles linéaires).
Mise à l'échelle
- `standard_scale` — int, float — centre-réduit : (x − moyenne) / écart-type.
- `minmax_scale` — int, float — ramène dans [0, 1] : (x − min) / (max − min).
Variables dérivées
- `pca` — int, float — analyse en composantes principales ; paramètre `n_components`.
- `date_features` — datetime — extrait des parties de date ; paramètre `parts` (année, mois, jour, jour de semaine…).
- `lag_features` (forecasting) — int, float — valeurs décalées ; paramètre `lags`.
- `rolling_features` (forecasting) — int, float — statistiques glissantes ; paramètres `window`, `stats`.
Texte (text_classification)
- `text_clean` — paramètres `lowercase`, `strip_punctuation`, `stopwords`.
- `tfidf` — paramètres `max_features`, `ngram_max`.
- `text_embed` — paramètre `encoder`.
Image (image_classification)
- `image_resize` (`size`), `image_normalize` (`preset`), `image_augment` (`flip`, `rotate_deg`).
Recommandation
- `min_interactions` — paramètres `min_user`, `min_item` (filtre utilisateurs/articles trop rares).

Les étapes autorisées dépendent du type de pipeline (`pipeline_types[*].step_types` du catalogue).

## Recommandation (E1 `POST /preprocessing/recommendations`)
Pour classification et régression, E1 applique des règles sur le schéma et le profil :
- R-ID-01 : colonnes identifiants (nom `id` ou `*_id`, ou texte dont toutes les valeurs de l'échantillon sont distinctes) → `drop_columns`.
- R-IMP-01 : colonnes numériques nullables → `impute_median` ; catégorielles/texte/booléennes nullables → `impute_most_frequent`.
- R-ENC-01 : colonnes catégorielles, texte et booléennes → `onehot`.
La cible n'est jamais incluse. Pour les autres types de pipeline, E1 renvoie le gabarit du catalogue partagé (règle R-TPL-<type>).

## Validation (E1 `POST /preprocessing/validate`) — codes
- PP_UNKNOWN_TRANSFORM (erreur) : type d'étape absent du catalogue.
- PP_UNKNOWN_COLUMN (erreur) : colonne absente du dataset.
- PP_DTYPE_MISMATCH (erreur) : l'étape ne s'applique pas au type de la colonne (ex. onehot sur un float).
- PP_TARGET_TRANSFORMED (erreur) : la cible serait transformée → fuite de données.
- PP_TARGET_DROPPED (erreur) : la cible serait supprimée.
- PP_UNKNOWN_TARGET (erreur) : cible absente du dataset.
- PP_SPLIT_MISMATCH (erreur) : le split n'appartient pas à cette version de dataset.
- PP_EMPTY_STEP (avertissement) : étape sans colonne.
Le statut global est error s'il y a une erreur, warning s'il n'y a que des avertissements, sinon ok.

## Enregistrement et aperçu
- `POST /preprocessing/specs` : refuse une spec avec erreur (SPEC_INVALID), sinon l'enregistre de façon immuable. Une spec identique (même hash canonique des étapes) pour la même version de dataset n'est pas dupliquée : l'id existant (`prep_…`) est renvoyé. Les versions sont numérotées par dataset.
- `POST /preprocessing/specs/{id}/preview` : estimation, sans transformer de données, du nombre de colonnes avant/après (onehot ajoute une colonne par modalité, drop en retire) et des colonnes encore incomplètes après imputation.

## Dans un workflow
`data.split` → `data.preprocess` (paramètre `steps`) → `train.model` (entrée `spec`).
À l'exécution, E4 envoie les étapes à E1 `POST /preprocessing/specs` et transmet l'id obtenu (`preprocess_spec_id`) à E2 avec le split.

## Limite actuelle (à dire honnêtement)
E2 reçoit `preprocess_spec_id` mais ne l'applique pas encore : à l'entraînement, il garde uniquement les colonnes int, float et bool (les catégorielles/texte sont ignorées, donc onehot n'a pas d'effet réel), puis remplace les manquants par la médiane. La spec est validée, versionnée et tracée, mais son effet sur le modèle est aujourd'hui limité à cela.
