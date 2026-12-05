"""Streaming and tabular profiling algorithms from E1."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd

class RunningMoments:
    """Welford one-pass moments; supports stable block merging (Chan/Pebay)."""
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0
        self.M3 = 0.0
        self.M4 = 0.0

    def update(self, values):
        for value in np.asarray(values, dtype=float).ravel():
            if not np.isfinite(value):
                continue
            old_n = self.n
            self.n += 1
            delta = value - self.mean
            delta_n = delta / self.n
            delta_n2 = delta_n * delta_n
            term1 = delta * delta_n * old_n
            self.M4 += (term1 * delta_n2 * (self.n*self.n - 3*self.n + 3)
                        + 6*delta_n2*self.M2 - 4*delta_n*self.M3)
            self.M3 += term1 * delta_n * (self.n - 2) - 3*delta_n*self.M2
            self.M2 += term1
            self.mean += delta_n
        return self

    def merge(self, other: "RunningMoments"):
        if other.n == 0:
            return self
        if self.n == 0:
            self.n, self.mean = other.n, other.mean
            self.M2, self.M3, self.M4 = other.M2, other.M3, other.M4
            return self
        a, b = self.n, other.n
        n = a + b
        d = other.mean - self.mean
        M2a, M2b = self.M2, other.M2
        M3a, M3b = self.M3, other.M3
        M4a, M4b = self.M4, other.M4
        mean = self.mean + d*b/n
        M2 = M2a + M2b + d*d*a*b/n
        M3 = (M3a + M3b + d**3*a*b*(a-b)/n**2
              + 3*d*(a*M2b - b*M2a)/n)
        M4 = (M4a + M4b
              + d**4*a*b*(a*a-a*b+b*b)/n**3
              + 6*d*d*(a*a*M2b+b*b*M2a)/n**2
              + 4*d*(a*M3b-b*M3a)/n)
        self.n, self.mean, self.M2, self.M3, self.M4 = n, mean, M2, M3, M4
        return self

    @property
    def variance(self):
        return self.M2/(self.n-1) if self.n > 1 else float("nan")

    @property
    def m2(self):
        return self.M2/self.n if self.n else float("nan")

    @property
    def m3(self):
        return self.M3/self.n if self.n else float("nan")

    @property
    def m4(self):
        return self.M4/self.n if self.n else float("nan")

    @property
    def skew_type2(self):
        if self.n <= 2 or self.m2 <= 0:
            return float("nan")
        return math.sqrt(self.n*(self.n-1))/(self.n-2) * self.m3/(self.m2**1.5)

    @property
    def kurtosis_excess_type2(self):
        if self.n <= 3 or self.m2 <= 0:
            return float("nan")
        return ((self.n-1)/((self.n-2)*(self.n-3))
                * ((self.n+1)*self.m4/(self.m2**2)-3*(self.n-1)))

def missing_rate(series: pd.Series) -> float:
    """Fraction of missing cells; pandas NA semantics."""
    return float(series.isna().mean()) if len(series) else float("nan")

def quantile_type7(values, q):
    """Hyndman-Fan type 7: NumPy method='linear'."""
    return np.quantile(np.asarray(values, dtype=float), q, method="linear")

def quantile_type8(values, q):
    """Hyndman-Fan type 8: NumPy method='median_unbiased'."""
    return np.quantile(np.asarray(values, dtype=float), q, method="median_unbiased")

def profile_numeric(series: pd.Series) -> dict:
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    moments = RunningMoments().update(x)
    if len(x):
        q1, med, q3 = np.quantile(x, [.25, .5, .75], method="linear")
        result = {
            "count_non_missing": int(len(x)),
            "missing_rate": missing_rate(series),
            "mean": moments.mean,
            "variance_sample": moments.variance,
            "std_sample": math.sqrt(moments.variance) if moments.n > 1 else float("nan"),
            "skew_type2": moments.skew_type2,
            "kurtosis_excess_type2": moments.kurtosis_excess_type2,
            "min": float(np.min(x)), "q1_type7": float(q1),
            "median_type7": float(med), "q3_type7": float(q3),
            "max": float(np.max(x)), "quantile_convention": "Hyndman-Fan type 7"
        }
    else:
        result = {"count_non_missing": 0, "missing_rate": missing_rate(series)}
    return result

def profile_dataframe(df: pd.DataFrame) -> dict:
    """Basic deterministic profile. Does not infer target or make destructive changes."""
    columns = {}
    for col in df.columns:
        s = df[col]
        item = {
            "dtype": str(s.dtype),
            "missing_count": int(s.isna().sum()),
            "missing_rate": missing_rate(s),
            "n_unique": int(s.nunique(dropna=True)),
            "duplicate_count_in_column": int(s.duplicated().sum())
        }
        if pd.api.types.is_numeric_dtype(s):
            item.update(profile_numeric(s))
        else:
            top = s.dropna().value_counts().head(10)
            item["top_categories"] = {str(k): int(v) for k, v in top.items()}
        columns[str(col)] = item
    return {
        "n_rows": int(len(df)), "n_columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": columns
    }
