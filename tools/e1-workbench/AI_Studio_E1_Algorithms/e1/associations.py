"""Association and multicollinearity measures used by E1."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, pearsonr, spearmanr, kendalltau
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif

def pearson(x, y):
    return float(pearsonr(np.asarray(x), np.asarray(y)).statistic)

def spearman(x, y):
    return float(spearmanr(np.asarray(x), np.asarray(y)).statistic)

def kendall_tau_b(x, y):
    return float(kendalltau(np.asarray(x), np.asarray(y), variant="b").statistic)

def eta_squared(numeric, categorical):
    frame = pd.DataFrame({"x": numeric, "g": categorical}).dropna()
    if frame.empty:
        return float("nan")
    overall = frame.x.mean()
    total = ((frame.x-overall)**2).sum()
    if total == 0:
        return 0.0
    between = sum(len(g)*(g.x.mean()-overall)**2 for _,g in frame.groupby("g"))
    return float(between/total)

def cramers_v_bergsma(x, y):
    """Bias-corrected Cramer's V (Bergsma)."""
    table = pd.crosstab(pd.Series(x), pd.Series(y))
    n = int(table.to_numpy().sum())
    r, c = table.shape
    if n <= 1 or min(r,c) <= 1:
        return float("nan")
    chi2 = chi2_contingency(table, correction=False)[0]
    phi2 = chi2/n
    phi2_corr = max(0.0, phi2 - ((r-1)*(c-1))/(n-1))
    r_corr = r - ((r-1)**2)/(n-1)
    c_corr = c - ((c-1)**2)/(n-1)
    denom = min(r_corr-1, c_corr-1)
    if denom <= 0:
        return float("nan")
    return float(np.sqrt(phi2_corr/denom))

def mutual_information(x, y, task="regression", random_state=42, n_neighbors=3):
    X = np.asarray(x).reshape(-1,1)
    y = np.asarray(y)
    if task == "classification":
        return float(mutual_info_classif(X, y, discrete_features="auto",
                                          n_neighbors=n_neighbors,
                                          random_state=random_state)[0])
    if task == "regression":
        return float(mutual_info_regression(X, y, discrete_features="auto",
                                            n_neighbors=n_neighbors,
                                            random_state=random_state)[0])
    raise ValueError("task must be 'classification' or 'regression'")

def correlation_matrix(X):
    """R = Z.T @ Z / (n-1), with sample standard deviation."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("X must be a 2D matrix with at least two rows")
    std = X.std(axis=0, ddof=1)
    safe = np.where(std == 0, 1.0, std)
    Z = (X-X.mean(axis=0))/safe
    R = Z.T @ Z/(X.shape[0]-1)
    return R

def vif_from_correlation(X, condition_threshold=1e12):
    """VIF_j = diag(inv(R)); returns warning for ill-conditioned R."""
    R = correlation_matrix(X)
    cond = float(np.linalg.cond(R))
    if not np.isfinite(cond) or cond > condition_threshold:
        return {"vif": [float("inf")]*R.shape[0], "condition_number": cond,
                "warning": "Correlation matrix singular or ill-conditioned"}
    invR = np.linalg.inv(R)
    return {"vif": np.diag(invR).astype(float).tolist(),
            "condition_number": cond, "warning": None}
