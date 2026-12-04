"""Class imbalance indicators from E1."""
import numpy as np
import pandas as pd

def class_imbalance_report(y):
    counts = pd.Series(y).value_counts(dropna=False)
    n = int(counts.sum())
    K = int(len(counts))
    if K == 0:
        return {"n": 0, "n_classes": 0}
    p = counts.to_numpy(dtype=float)/n
    entropy = -np.sum(p[p > 0]*np.log(p[p > 0]))/np.log(K) if K > 1 else 0.0
    return {
        "counts": {str(k): int(v) for k,v in counts.items()},
        "n": n, "n_classes": K,
        "class_proportions": {str(k): float(v) for k,v in zip(counts.index, p)},
        "imbalance_ratio": float(counts.max()/counts.min()),
        "normalized_entropy": float(entropy),
        "balanced_class_weights": {str(k): float(n/(K*v)) for k,v in counts.items()}
    }
