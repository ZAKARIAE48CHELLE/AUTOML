import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PREP_PY = Path(__file__).resolve().parents[1] / "py"
if str(_PREP_PY) not in sys.path:
    sys.path.insert(0, str(_PREP_PY))

from aistudio_prep import build_preprocessor


def test_per_fold_fit_prevents_leakage_and_handles_unseen_categories():
    train_df = pd.DataFrame({
        "age": [10.0, 20.0, np.nan, 30.0],
        "city": ["Paris", "Lyon", "Paris", "Lyon"],
        "user_id": ["u1", "u2", "u3", "u4"],
    })
    val_df = pd.DataFrame({
        "age": [1000.0, np.nan],
        "city": ["Marseille", "Paris"],  # unseen category "Marseille"
        "user_id": ["u5", "u6"],
    })

    steps = [
        {"type": "drop_columns", "columns": ["user_id"]},
        {"type": "impute_median", "columns": ["age"]},
        {"type": "standard_scale", "columns": ["age"]},
        {"type": "impute_most_frequent", "columns": ["city"]},
        {"type": "onehot", "columns": ["city"]},
    ]
    dtypes = {"age": "float", "city": "category", "user_id": "string"}

    prep = build_preprocessor(steps=steps, feature_columns=["age", "city", "user_id"], dtypes=dtypes)
    X_tr = prep.fit_transform(train_df)
    X_va = prep.transform(val_df)

    # Train median of [10, 20, 30] is 20.0; mean after imputation is 20.0 -> scaled value at row 2 is 0.0
    assert X_tr.shape == (4, 3)  # age + 2 onehot city cols (Lyon, Paris)
    assert np.isclose(X_tr[2, 0], 0.0)

    # Val NaN must be filled with TRAIN median (20.0), NOT val's 1000.0 -> scaled value is 0.0
    assert np.isclose(X_va[1, 0], 0.0)
    # Unseen category "Marseille" must produce all-zero one-hot row without raising
    assert np.allclose(X_va[0, 1:], [0.0, 0.0])


def test_fallback_numeric_median_when_steps_empty():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": ["x", "y", "z"]})
    prep = build_preprocessor(steps=[], feature_columns=["a", "b"], dtypes={"a": "float", "b": "string"})
    out = prep.fit_transform(df)
    assert out.shape == (3, 1)
    assert np.isclose(out[1, 0], 2.0)


def test_text_column_is_vectorized_with_tfidf_and_missing_text_is_accepted():
    df = pd.DataFrame({"review": ["Très bon produit !", "Mauvais produit, le pire", None], "n": [1.0, 2.0, 3.0]})
    steps = [
        {"type": "text_clean", "columns": ["review"], "params": {}},
        {"type": "tfidf", "columns": ["review"], "params": {"ngram_max": 1}},
    ]
    prep = build_preprocessor(steps=steps, feature_columns=["review", "n"], dtypes={"review": "text", "n": "float"})
    out = prep.fit_transform(df)
    vocabulary = set(prep.named_transformers_["col_review"].named_steps["tfidf"].vocabulary_)
    assert vocabulary == {"très", "bon", "produit", "mauvais", "pire"}  # lower case, no punctuation, no "le"
    assert out.shape == (3, 6)
    missing = pd.DataFrame({"review": pd.Series([np.nan], dtype=object), "n": [1.0]})
    assert prep.transform(missing).shape == (1, 6)
