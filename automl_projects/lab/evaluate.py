"""Test scores and model explanations. Works with any adapter.

Predictions always have the same shape:
  classification -> probabilities, one column per class (in the order of split.json "classes")
  regression     -> one value per row
"""
import math
import time

import numpy as np

from .contracts import LabError

# primary metric -> True if a higher value is better
PRIMARY = {"binary": ("roc_auc", True), "multiclass": ("log_loss", False), "regression": ("rmse", False)}


def check_predictions(pred, n_rows, meta):
    pred = np.asarray(pred, dtype=float)
    if meta["task"] == "regression":
        pred = pred.reshape(-1)
        expected = (n_rows,)
    else:
        expected = (n_rows, len(meta["classes"]))
    if pred.shape != expected:
        raise LabError("The model returned predictions of shape %s instead of %s." % (pred.shape, expected))
    if not np.isfinite(pred).all():
        raise LabError("The model returned invalid predictions (NaN or infinity).")
    return pred


def score(y, pred, meta):
    """Every test score for the task."""
    from sklearn import metrics as m

    if meta["task"] == "regression":
        return {
            "rmse": float(math.sqrt(np.mean((y - pred) ** 2))),
            "mae": float(np.mean(np.abs(y - pred))),
            "r2": float(m.r2_score(y, pred)),
        }
    labels = list(range(len(meta["classes"])))
    proba = np.clip(pred, 1e-15, None)
    proba = proba / proba.sum(axis=1, keepdims=True)
    hard = pred.argmax(axis=1)
    out = {"accuracy": float(m.accuracy_score(y, hard)), "log_loss": float(m.log_loss(y, proba, labels=labels))}
    if meta["task"] == "binary":
        out["roc_auc"] = float(m.roc_auc_score(y, pred[:, 1]))
        out["f1"] = float(m.f1_score(y, hard, zero_division=0))
    else:
        out["f1_macro"] = float(m.f1_score(y, hard, labels=labels, average="macro", zero_division=0))
    return out


def permutation_importance(predict, X, y, meta, seed, max_rows=300, repeats=3):
    """Shuffle one column at a time and measure how much the primary score gets worse."""
    name, higher = PRIMARY[meta["task"]]
    rng = np.random.RandomState(seed)
    if len(X) > max_rows:
        if meta["task"] == "regression":
            keep = np.sort(rng.choice(len(X), max_rows, replace=False))
        else:
            # Keep at least one row of each class, then fill the rest at random.
            first = [int(rng.choice(np.flatnonzero(y == c))) for c in np.unique(y)]
            others = np.setdiff1d(np.arange(len(X)), first)
            extra = rng.choice(others, max_rows - len(first), replace=False)
            keep = np.sort(np.concatenate([first, extra]))
        X, y = X.iloc[keep].reset_index(drop=True), y[keep]
    base = score(y, check_predictions(predict(X), len(X), meta), meta)[name]
    rows = []
    for col in [c["name"] for c in meta["features"]]:
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[col] = X[col].to_numpy()[rng.permutation(len(X))]
            s = score(y, check_predictions(predict(shuffled), len(X), meta), meta)[name]
            drops.append((base - s) if higher else (s - base))
        rows.append({"feature": col, "importance": float(np.mean(drops)), "std": float(np.std(drops))})
    rows.sort(key=lambda r: -r["importance"])
    return {"method": "permutation importance", "metric": name, "rows_used": int(len(X)),
            "repeats": repeats, "baseline_score": float(base), "features": rows}


def what_if(predict, row, meta):
    """Replace one value at a time with its typical training value and measure the change."""
    def output(frame):
        pred = check_predictions(predict(frame), 1, meta)
        return float(pred[0]) if meta["task"] == "regression" else float(pred[0, target])

    if meta["task"] == "regression":
        target = None
        label = meta["target"]
    else:
        first = check_predictions(predict(row), 1, meta)
        target = int(first[0].argmax())
        label = meta["classes"][target]
    original = output(row)
    changes = []
    for col in meta["features"]:
        changed = row.copy()
        changed[col["name"]] = np.array([col["typical"]], dtype=float if col["kind"] == "numeric" else object)
        value = output(changed)
        changes.append({"feature": col["name"], "typical_value": col["typical"],
                        "prediction_if_typical": value, "effect": original - value})
    changes.sort(key=lambda c: -abs(c["effect"]))
    return {"method": "what-if (one value replaced at a time)", "explains": label, "changes": changes}


def timed_predict(predict, X, meta):
    start = time.perf_counter()
    pred = predict(X)
    seconds = time.perf_counter() - start
    return check_predictions(pred, len(X), meta), seconds
