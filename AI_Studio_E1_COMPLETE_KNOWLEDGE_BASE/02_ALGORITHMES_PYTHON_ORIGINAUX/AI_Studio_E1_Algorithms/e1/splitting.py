"""Split planning helpers. These functions produce indices/counts; caller validates feasibility."""
import math
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

def _largest_remainder(class_counts, ratio):
    raw = {k: ratio*v for k,v in class_counts.items()}
    alloc = {k: int(math.floor(v)) for k,v in raw.items()}
    target_total = int(round(ratio*sum(class_counts.values())))
    remaining = target_total-sum(alloc.values())
    order = sorted(raw, key=lambda k: (raw[k]-alloc[k]), reverse=True)
    for k in order[:remaining]:
        alloc[k] += 1
    return alloc

def stratified_counts_largest_remainder(y, ratios):
    """Allocate class counts for train and validation; test is residual."""
    ratios = dict(ratios)
    if "train" not in ratios:
        raise ValueError("ratios must include train")
    if "validation" not in ratios:
        ratios["validation"] = 0.0
    if sum(ratios.values()) > 1 + 1e-12 or any(v < 0 for v in ratios.values()):
        raise ValueError("ratios must be non-negative and sum to <= 1")
    counts = pd.Series(y).value_counts().to_dict()
    train = _largest_remainder(counts, ratios["train"])
    val = _largest_remainder(counts, ratios["validation"])
    test = {k: counts[k]-train[k]-val[k] for k in counts}
    if any(v < 0 for v in test.values()):
        raise ValueError("Infeasible ratios/class counts")
    return {"train": train, "validation": val, "test": test}

def random_split_indices(n, train_size=.7, validation_size=.15, random_state=42, stratify=None):
    idx = np.arange(n)
    temp_size = 1-train_size
    train_idx, temp_idx = train_test_split(idx, train_size=train_size, random_state=random_state,
                                           stratify=stratify)
    val_fraction_of_temp = validation_size/temp_size
    strat_temp = np.asarray(stratify)[temp_idx] if stratify is not None else None
    val_idx, test_idx = train_test_split(temp_idx, train_size=val_fraction_of_temp,
                                         random_state=random_state, stratify=strat_temp)
    return train_idx, val_idx, test_idx

def group_split_indices(groups, test_size=.2, random_state=42):
    idx = np.arange(len(groups))
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train, test = next(splitter.split(idx, groups=groups))
    return train, test

def chronological_split_indices(times, train_ratio=.7, validation_ratio=.15):
    t = pd.to_datetime(pd.Series(times), errors="raise")
    order = np.argsort(t.to_numpy(), kind="stable")
    n = len(order)
    a = int(round(train_ratio*n))
    b = int(round((train_ratio+validation_ratio)*n))
    return order[:a], order[a:b], order[b:]

def duplicate_contamination_probability(k, r_train=.7, r_val=.15, r_test=.15):
    if k < 1 or min(r_train,r_val,r_test) < 0 or not np.isclose(r_train+r_val+r_test,1):
        raise ValueError("k>=1 and split ratios must sum to 1")
    return 1-(1-r_train)**k-(1-r_test)**k+r_val**k
