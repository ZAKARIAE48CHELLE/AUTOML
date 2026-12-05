"""Load a saved split the same way in every environment (needs pandas and NumPy)."""
import hashlib

import numpy as np
import pandas as pd

from .contracts import LabError, read_json, split_dir


def file_hash(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def to_features(df, meta):
    """Apply the saved column types: numbers become floats, everything else text."""
    out = {}
    for col in meta["features"]:
        name = col["name"]
        if name not in df.columns:
            raise LabError("Missing column: %s" % name)
        series = df[name]
        if col["kind"] == "numeric":
            try:
                out[name] = pd.to_numeric(series).astype(float)
            except (ValueError, TypeError):
                raise LabError("Column '%s' must contain numbers." % name)
        else:
            text = series.astype(object)
            out[name] = text.where(text.isna(), text.astype(str)).where(text.notna(), None)
    return pd.DataFrame(out, index=df.index)


def load_part(split_id, part):
    """Return (X, y, meta) for 'train' or 'test', after checking that the file has not changed."""
    folder = split_dir(split_id)
    meta = read_json(folder / "split.json")
    path = folder / (part + ".csv")
    if file_hash(path) != meta["hashes"][part]:
        raise LabError("The saved %s data has changed since the split was created." % part)
    # Only empty cells are missing. Text such as "NA" or "None" is kept as a real category.
    text_cols = {c["name"]: str for c in meta["features"] if c["kind"] != "numeric"}
    if meta["task"] != "regression":
        text_cols[meta["target"]] = str
    df = pd.read_csv(str(path), dtype=text_cols, keep_default_na=False, na_values=[""])
    X = to_features(df, meta)
    if meta["task"] == "regression":
        y = df[meta["target"]].astype(float).to_numpy()
    else:
        codes = {c: i for i, c in enumerate(meta["classes"])}
        y = df[meta["target"]].map(codes).to_numpy()
        if pd.isna(y).any():
            raise LabError("The %s data contains an unknown class." % part)
        y = y.astype(np.int64)
    return X, y, meta
