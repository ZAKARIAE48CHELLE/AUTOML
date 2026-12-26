"""Shared tabular preprocessing builder for AI Studio (E1 spec -> sklearn Pipeline).

Built so E2 fits preprocessing strictly on the training fold inside cross-validation
and bundles the fitted preprocessor into the saved model artifact (zero data leakage).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

NUMERIC_DTYPES = ("int", "float", "bool")

_STEP_FACTORIES = {
    "impute_median": lambda: SimpleImputer(strategy="median"),
    "impute_mean": lambda: SimpleImputer(strategy="mean"),
    "impute_most_frequent": lambda: SimpleImputer(strategy="most_frequent"),
    "onehot": lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "standard_scale": lambda: StandardScaler(),
    "minmax_scale": lambda: MinMaxScaler(),
    "pca": lambda: PCA(n_components=0.95),
}

_IMPUTER_TYPES = {"impute_median", "impute_mean", "impute_most_frequent"}
_ENCODER_TYPES = {"onehot", "ordinal"}

# Negations (ne, pas, jamais...) are kept on purpose: they carry the meaning in sentiment tasks.
_FR_STOPWORDS = (
    "au aux avec ce ces cet cette dans de des du elle elles en est et eux il ils je la le les leur leurs lui ma mais me "
    "mes moi mon nos notre nous on ou par pour qu que qui sa se ses son sont sur ta te tes toi ton tu un une vos votre vous"
).split()
_STOPWORDS = {"fr": _FR_STOPWORDS, "en": "english"}


def _as_texts(X: Any) -> List[str]:
    """One column -> list of texts. A missing text is "" whether pandas gives None (pandas 2) or NaN (pandas 3)."""
    return ["" if v is None or v != v else str(v) for v in np.asarray(X, dtype=object).ravel()]


def _text_pipeline(clean: Optional[Dict[str, Any]], tfidf: Dict[str, Any]) -> Pipeline:
    """One raw text column -> TF-IDF. text_clean (its params, or None without that step) is applied by the vectorizer."""
    options: Dict[str, Any] = {"lowercase": False, "token_pattern": r"(?u)\S+"}
    if clean is not None:
        options = {
            "lowercase": clean.get("lowercase", True),
            "token_pattern": r"(?u)\b\w\w+\b" if clean.get("strip_punctuation", True) else r"(?u)\S+",
            "stop_words": _STOPWORDS.get(clean.get("stopwords", "fr")),
        }
    return Pipeline([
        ("texts", FunctionTransformer(_as_texts)),  # the vectorizer takes a 1-D list of texts
        ("tfidf", TfidfVectorizer(max_features=int(tfidf.get("max_features", 20000)),
                                  ngram_range=(1, int(tfidf.get("ngram_max", 2))), **options)),
    ])


def build_preprocessor(
    steps: Optional[List[Dict[str, Any]]],
    feature_columns: List[str],
    dtypes: Optional[Dict[str, str]] = None,
) -> ColumnTransformer:
    """Builds an unfitted ColumnTransformer from an E1 PreprocessSpec step list."""
    dtypes = dtypes or {}
    steps = steps or []

    dropped = {
        col
        for step in steps
        if step.get("type") == "drop_columns"
        for col in (step.get("columns") or [])
    }

    col_steps: Dict[str, List[str]] = {c: [] for c in feature_columns if c not in dropped}
    for step in steps:
        stype = step.get("type")
        if stype not in _STEP_FACTORIES:
            continue
        for col in step.get("columns") or []:
            if col in col_steps:
                col_steps[col].append(stype)

    text_params: Dict[str, Dict[str, Dict[str, Any]]] = {"text_clean": {}, "tfidf": {}}
    for step in steps:
        if step.get("type") in text_params:
            for col in step.get("columns") or []:
                text_params[step["type"]][col] = step.get("params") or {}

    transformers = []
    for col, stypes in col_steps.items():
        if col in text_params["tfidf"]:
            transformers.append((f"col_{col}", _text_pipeline(text_params["text_clean"].get(col), text_params["tfidf"][col]), [col]))
            continue

        dtype = dtypes.get(col, "float")
        is_numeric = dtype in NUMERIC_DTYPES
        has_encoder = any(s in _ENCODER_TYPES for s in stypes)

        if not is_numeric and not has_encoder:
            continue  # Drop raw text/category columns unless explicitly encoded

        chain: List[tuple[str, Any]] = []
        if not any(s in _IMPUTER_TYPES for s in stypes):
            default_imp = "impute_median" if is_numeric else "impute_most_frequent"
            chain.append((default_imp, _STEP_FACTORIES[default_imp]()))

        for idx, stype in enumerate(stypes):
            chain.append((f"{stype}_{idx}", _STEP_FACTORIES[stype]()))

        transformers.append((f"col_{col}", Pipeline(chain), [col]))

    if not transformers:
        # Ultimate fallback: keep numeric columns with median imputation
        num_cols = [c for c in feature_columns if c not in dropped and dtypes.get(c, "float") in NUMERIC_DTYPES]
        if num_cols:
            transformers.append(("num_fallback", SimpleImputer(strategy="median"), num_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
