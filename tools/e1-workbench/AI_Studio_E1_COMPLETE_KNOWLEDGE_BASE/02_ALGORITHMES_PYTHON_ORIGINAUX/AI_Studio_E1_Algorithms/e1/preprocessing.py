"""Train-only preprocessing transformations and sklearn pipelines."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler, MinMaxScaler, PowerTransformer
from sklearn.feature_selection import VarianceThreshold

def boxcox_transform_fit(X_train, X_other=None):
    """Fit Box-Cox lambdas on positive training columns; return transformed arrays and lambdas."""
    X_train = np.asarray(X_train, dtype=float)
    if np.any(X_train <= 0):
        raise ValueError("Box-Cox requires strictly positive values")
    transformed, lambdas = stats.boxcox(X_train, axis=0)
    if X_other is None:
        return transformed, np.asarray(lambdas)
    X_other = np.asarray(X_other, dtype=float)
    # Apply each train-estimated lambda to held-out data.
    out = np.column_stack([stats.boxcox(X_other[:,j], lmbda=lambdas[j])
                           for j in range(X_other.shape[1])])
    return transformed, out, np.asarray(lambdas)

def yeojohnson_transform_fit(X_train, X_other=None):
    """Fit Yeo-Johnson on train and apply the same fitted PowerTransformer elsewhere."""
    transformer = PowerTransformer(method="yeo-johnson", standardize=False)
    train_out = transformer.fit_transform(np.asarray(X_train, dtype=float))
    if X_other is None:
        return train_out, transformer
    other_out = transformer.transform(np.asarray(X_other, dtype=float))
    return train_out, other_out, transformer

def frequency_mapping_fit(series):
    s = pd.Series(series)
    return (s.value_counts(dropna=False)/len(s)).to_dict()

def frequency_mapping_transform(series, mapping, unknown_value=0.0):
    return pd.Series(series).map(mapping).fillna(unknown_value).to_numpy(dtype=float)

def additive_target_encoding_crossfit(X, y, n_splits=5, smoothing=10.0, random_state=42):
    """Binary target additive Beta-Binomial encoding with OOF train encodings.

    Returns OOF encodings and a mapping fitted on all supplied training rows for inference.
    For multi-class targets, build one mapping per class (not implemented here).
    """
    from sklearn.model_selection import StratifiedKFold
    X = pd.Series(X).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True).astype(float)
    if not set(y.dropna().unique()).issubset({0.0,1.0}):
        raise ValueError("This implementation supports binary targets encoded as 0/1 only")
    if X.isna().any() or y.isna().any():
        raise ValueError("Handle missing category/target values before target encoding")
    prior = float(y.mean())
    oof = np.empty(len(X), dtype=float)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr, va in cv.split(X, y):
        tmp = pd.DataFrame({"x":X.iloc[tr], "y":y.iloc[tr]})
        stats_map = tmp.groupby("x").y.agg(["sum","count"])
        mapping = ((stats_map["sum"] + smoothing*prior)/(stats_map["count"]+smoothing)).to_dict()
        oof[va] = X.iloc[va].map(mapping).fillna(prior).to_numpy()
    full = pd.DataFrame({"x":X, "y":y}).groupby("x").y.agg(["sum","count"])
    mapping = ((full["sum"]+smoothing*prior)/(full["count"]+smoothing)).to_dict()
    return oof, mapping, prior

def build_tabular_preprocessor(numeric_strategy="median", scaler="standard",
                               categorical_strategy="most_frequent"):
    """Build a sklearn ColumnTransformer. Call fit only after split, on X_train."""
    numeric_steps = [("imputer", SimpleImputer(strategy=numeric_strategy))]
    if scaler == "standard":
        numeric_steps.append(("scaler", StandardScaler()))
    elif scaler == "robust":
        numeric_steps.append(("scaler", RobustScaler()))
    elif scaler == "minmax":
        numeric_steps.append(("scaler", MinMaxScaler()))
    elif scaler in (None, "none"):
        pass
    else:
        raise ValueError("scaler must be standard, robust, minmax or none")
    categorical_steps = [
        ("imputer", SimpleImputer(strategy=categorical_strategy)),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), selector_numeric),
        ("categorical", Pipeline(categorical_steps), selector_categorical)
    ], remainder="drop")

def selector_numeric(df):
    return df.select_dtypes(include=["number"]).columns.tolist()

def selector_categorical(df):
    return df.select_dtypes(exclude=["number"]).columns.tolist()
