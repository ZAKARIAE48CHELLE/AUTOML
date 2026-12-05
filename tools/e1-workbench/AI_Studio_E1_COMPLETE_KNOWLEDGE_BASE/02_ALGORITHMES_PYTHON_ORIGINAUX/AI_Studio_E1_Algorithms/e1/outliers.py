"""Outlier flags. These functions flag observations; they never delete rows."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

def tukey_flags(values, factor=1.5):
    x = np.asarray(values, dtype=float)
    valid = np.isfinite(x)
    flags = np.zeros(x.shape, dtype=bool)
    if valid.sum() == 0:
        return flags, {"q1": np.nan, "q3": np.nan, "iqr": np.nan}
    q1, q3 = np.quantile(x[valid], [.25, .75], method="linear")
    iqr = q3-q1
    flags[valid] = (x[valid] < q1-factor*iqr) | (x[valid] > q3+factor*iqr)
    return flags, {"q1": float(q1), "q3": float(q3), "iqr": float(iqr),
                   "lower_bound": float(q1-factor*iqr), "upper_bound": float(q3+factor*iqr)}

def zscore_flags(values, threshold=3.0):
    x = np.asarray(values, dtype=float)
    valid = np.isfinite(x)
    flags = np.zeros(x.shape, dtype=bool)
    if valid.sum() < 2:
        return flags, {"mean": np.nan, "std": np.nan}
    mean, std = np.mean(x[valid]), np.std(x[valid], ddof=1)
    if std > 0:
        flags[valid] = np.abs((x[valid]-mean)/std) > threshold
    return flags, {"mean": float(mean), "std": float(std), "threshold": threshold}

def modified_zscore_flags(values, threshold=3.5):
    x = np.asarray(values, dtype=float)
    valid = np.isfinite(x)
    flags = np.zeros(x.shape, dtype=bool)
    if valid.sum() == 0:
        return flags, {"median": np.nan, "mad": np.nan, "fallback": None}
    med = np.median(x[valid])
    mad = np.median(np.abs(x[valid]-med))
    if mad > 0:
        score = 0.6745*(x[valid]-med)/mad
        flags[valid] = np.abs(score) > threshold
        fallback = None
    else:
        iqr_flags, stats = tukey_flags(x, factor=1.5)
        flags = iqr_flags
        fallback = "IQR because MAD=0"
    return flags, {"median": float(med), "mad": float(mad),
                   "threshold": threshold, "fallback": fallback}

def isolation_forest_flags(X, contamination="auto", random_state=42, **kwargs):
    model = IsolationForest(contamination=contamination, random_state=random_state, **kwargs)
    labels = model.fit_predict(X)
    # sklearn returns -1 for outliers, +1 for inliers
    return labels == -1, model
