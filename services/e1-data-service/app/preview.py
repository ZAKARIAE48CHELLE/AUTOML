"""Before/after preview of preprocessing steps on the stored sample rows."""
import math
import random
import statistics
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from .tabular import PREVIEW_MAX_ROWS


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None


def training_sample(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    """The training rows of a split (at most PREVIEW_MAX_ROWS, drawn at random) and how the page describes them."""
    if len(rows) <= PREVIEW_MAX_ROWS:
        return rows, f"{len(rows)} lignes d'entraînement du split"
    return (random.Random(0).sample(rows, PREVIEW_MAX_ROWS),
            f"{PREVIEW_MAX_ROWS} lignes tirées des {len(rows)} lignes d'entraînement du split")


def apply_preview_steps(
    schema_cols: List[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    steps: List[Dict[str, Any]],
    limit: int = 10,
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply E1 preprocessing steps to sample rows for live before/after preview."""
    sample_before = [dict(r) for r in rows[:limit]]
    if not rows:
        cols_meta = [{"name": c["name"], "dtype": c["dtype"]} for c in schema_cols]
        return cols_meta, [], []

    # Work on all preview rows for statistics, then slice to `limit` at the end
    work_rows = [dict(r) for r in rows]
    col_types: Dict[str, str] = {c["name"]: c["dtype"] for c in schema_cols}
    col_order: List[str] = [c["name"] for c in schema_cols]

    for step in steps:
        stype = step.get("type", "")
        cols = [c for c in (step.get("columns") or []) if c in col_types]
        if not cols:
            continue

        if stype == "drop_columns":
            drop_set = set(cols)
            col_order = [c for c in col_order if c not in drop_set]
            for c in drop_set:
                col_types.pop(c, None)
            for r in work_rows:
                for c in drop_set:
                    r.pop(c, None)

        elif stype == "impute_median":
            for c in cols:
                vals = [v for r in work_rows if (v := _to_float(r.get(c))) is not None]
                fill = round(statistics.median(vals), 4) if vals else 0.0
                for r in work_rows:
                    if _to_float(r.get(c)) is None:
                        r[c] = fill

        elif stype == "impute_mean":
            for c in cols:
                vals = [v for r in work_rows if (v := _to_float(r.get(c))) is not None]
                fill = round(statistics.mean(vals), 4) if vals else 0.0
                for r in work_rows:
                    if _to_float(r.get(c)) is None:
                        r[c] = fill

        elif stype == "impute_most_frequent":
            for c in cols:
                vals = [r.get(c) for r in work_rows if r.get(c) is not None and r.get(c) != ""]
                fill = Counter(vals).most_common(1)[0][0] if vals else ""
                for r in work_rows:
                    if r.get(c) is None or r.get(c) == "":
                        r[c] = fill

        elif stype == "standard_scale":
            for c in cols:
                vals = [v for r in work_rows if (v := _to_float(r.get(c))) is not None]
                if len(vals) >= 2:
                    mu = statistics.mean(vals)
                    sd = statistics.pstdev(vals)
                    for r in work_rows:
                        v = _to_float(r.get(c))
                        if v is not None:
                            r[c] = round((v - mu) / sd, 4) if sd > 0 else 0.0
                col_types[c] = "float"

        elif stype == "minmax_scale":
            for c in cols:
                vals = [v for r in work_rows if (v := _to_float(r.get(c))) is not None]
                if vals:
                    lo, hi = min(vals), max(vals)
                    span = hi - lo
                    for r in work_rows:
                        v = _to_float(r.get(c))
                        if v is not None:
                            r[c] = round((v - lo) / span, 4) if span > 0 else 0.0
                col_types[c] = "float"

        elif stype == "ordinal":
            for c in cols:
                cats = sorted({str(r.get(c)) for r in work_rows if r.get(c) is not None and r.get(c) != ""})
                mapping = {cat: idx for idx, cat in enumerate(cats)}
                for r in work_rows:
                    val = r.get(c)
                    r[c] = mapping.get(str(val), -1) if val is not None and val != "" else None
                col_types[c] = "int"

        elif stype == "onehot":
            for c in cols:
                if c not in col_order:
                    continue
                cats = list(dict.fromkeys(
                    str(r.get(c)) for r in work_rows if r.get(c) is not None and r.get(c) != ""
                ))[:12]
                idx = col_order.index(c)
                new_cols = [f"{c}_{cat}" for cat in cats]
                for r in work_rows:
                    val = r.pop(c, None)
                    sval = str(val) if val is not None and val != "" else None
                    for cat, nc in zip(cats, new_cols):
                        r[nc] = 1 if sval == cat else 0
                col_types.pop(c, None)
                for nc in new_cols:
                    col_types[nc] = "int"
                col_order = col_order[:idx] + new_cols + col_order[idx + 1:]

    cols_meta = [{"name": c, "dtype": col_types.get(c, "string")} for c in col_order]
    return cols_meta, sample_before, work_rows[:limit]
