"""Leakage checks for split datasets."""
import hashlib
import pandas as pd

def _row_hashes(df, columns=None):
    data = df[columns] if columns is not None else df
    normalized = data.astype("string").fillna("<NA>")
    return pd.util.hash_pandas_object(normalized, index=False).astype("uint64")

def duplicate_overlap(train, validation=None, test=None, columns=None):
    train_hash = set(_row_hashes(train, columns).tolist())
    result = {}
    for name, frame in (("validation", validation), ("test", test)):
        if frame is None:
            continue
        hashes = _row_hashes(frame, columns)
        overlap = set(hashes.tolist()) & train_hash
        result[name] = {"overlap_count": len(overlap), "critical": len(overlap) > 0}
    return result

def group_overlap(train_groups, validation_groups=None, test_groups=None):
    a = set(pd.Series(train_groups).dropna().tolist())
    result = {}
    for name, groups in (("validation", validation_groups), ("test", test_groups)):
        if groups is None:
            continue
        overlap = a & set(pd.Series(groups).dropna().tolist())
        result[name] = {"overlap_count": len(overlap), "critical": len(overlap)>0}
    return result

def chronological_order_check(train_times, validation_times, test_times):
    tr = pd.to_datetime(pd.Series(train_times))
    va = pd.to_datetime(pd.Series(validation_times))
    te = pd.to_datetime(pd.Series(test_times))
    ok = (tr.max() < va.min() < te.min())
    return {"valid": bool(ok), "train_max": str(tr.max()),
            "validation_min": str(va.min()), "test_min": str(te.min())}
