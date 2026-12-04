"""Datasets and locked train/test splits. Runs in the server environment."""
import hashlib
import importlib.util
import io
import json
import re
import shutil
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .contracts import (LabError, LIBRARIES, ROOT, SPLITS_DIR, TASKS, UPLOADS_DIR, check_id, new_id,
                        read_json, split_dir, write_json)
from .frames import file_hash

MAX_BYTES = 50 * 1024 * 1024
MAX_ROWS = 50_000
MAX_COLUMNS = 200
MAX_CLASSES = 20
MIN_ROWS = 50
MIN_PER_CLASS = 10

# The 8 generators already in the project folders. "signal" lists the columns used in each
# generator's target formula; "related" lists columns built from those columns.
SYNTHETIC = {
    "01_autogluon": ("Customer churn", "generate_churn_dataset", "churn",
                     ["monthly_charges", "contract_type", "tenure_months", "support_tickets", "payment_method"],
                     ["total_charges"]),
    "02_flaml": ("Loan default", "generate_loan_dataset", "loan_status",
                 ["credit_score", "debt_to_income", "loan_amount", "annual_income", "employment_years",
                  "home_ownership"], []),
    "03_h2o_automl": ("Employee attrition", "generate_attrition_dataset", "attrition",
                      ["overtime", "job_satisfaction", "work_life_balance", "distance_from_home",
                       "monthly_income", "num_companies_worked"], []),
    "04_pycaret": ("Heart disease", "generate_cardio_dataset", "heart_disease",
                   ["age", "sex", "resting_bp", "cholesterol", "fasting_bs", "chest_pain_type",
                    "exercise_angina", "max_heart_rate"], []),
    "05_tpot": ("Network intrusion", "generate_network_dataset", "is_intrusion",
                ["failed_logins", "src_bytes", "dst_bytes", "count_srv", "diff_srv_rate"],
                ["logged_in", "same_srv_rate"]),
    "06_autosklearn": ("Bank deposit", "generate_bank_dataset", "subscribed",
                       ["duration", "balance", "housing", "loan", "pdays", "campaign"], ["previous"]),
    "07_tabpfn": ("Drug response", "generate_clinical_biomarker_dataset", "drug_response",
                  ["biomarker_01", "biomarker_02", "biomarker_03", "biomarker_04", "biomarker_05",
                   "biomarker_06"], []),
    "08_agentic_automl": ("Customer lifetime value", "generate_customer_value_dataset",
                          "customer_lifetime_value",
                          ["annual_visits", "avg_cart_value", "loyalty_member", "age", "discount_affinity"], []),
}


def list_datasets():
    out = [{"ref": "synthetic:" + k, "name": v[0], "kind": "synthetic", "target": v[2]}
           for k, v in SYNTHETIC.items()]
    if UPLOADS_DIR.exists():
        for path in sorted(UPLOADS_DIR.glob("*.json")):
            info = read_json(path)
            out.append({"ref": "upload:" + info["id"], "name": info["name"], "kind": "upload",
                        "target": None, "rows": info["rows"]})
    return out


def save_upload(name, content):
    """Check an uploaded CSV, then save it. Nothing is removed or sampled."""
    if not content:
        raise LabError("The file is empty.")
    if len(content) > MAX_BYTES:
        raise LabError("The file is larger than 50 MB.")
    df = _parse_csv(content)
    if len(df) > MAX_ROWS:
        raise LabError("The file has %d rows; the limit is %d. Please reduce it yourself so that you "
                       "control which rows are kept." % (len(df), MAX_ROWS))
    if len(df) < MIN_ROWS:
        raise LabError("The file needs at least %d rows." % MIN_ROWS)
    if not 2 <= len(df.columns) <= MAX_COLUMNS:
        raise LabError("The file needs between 2 and %d columns." % MAX_COLUMNS)
    upload_id = hashlib.sha256(content).hexdigest()[:12]
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / (upload_id + ".csv")).write_bytes(content)
    safe_name = re.sub(r"[^\w .()-]", "_", name or "data.csv")[:80]
    info = {"id": upload_id, "name": safe_name, "rows": len(df), "columns": list(df.columns)}
    write_json(UPLOADS_DIR / (upload_id + ".json"), info)
    return {"ref": "upload:" + upload_id, **info}


def _parse_csv(content):
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise LabError("The file must be a UTF-8 CSV.")
    try:
        with warnings.catch_warnings():
            # pandas only warns when rows are longer than the header, then drops the extra values.
            warnings.simplefilter("error", pd.errors.ParserWarning)
            df = pd.read_csv(io.StringIO(text), low_memory=False, index_col=False)
            header = pd.read_csv(io.StringIO(text), header=None, nrows=1, dtype=str).iloc[0]
    except (ValueError, pd.errors.ParserError, pd.errors.ParserWarning) as e:
        raise LabError("The CSV could not be read: %s" % e)
    names = [str(h).strip() for h in header]
    if any(not n or n.lower() == "nan" for n in names):
        raise LabError("Every column needs a name.")
    if len(set(names)) != len(names):
        raise LabError("Column names must be unique.")
    df.columns = names
    return df


def load_dataset(ref, rows=None, seed=42):
    """Return (DataFrame, name, default target)."""
    kind, _, key = (ref or "").partition(":")
    if kind == "synthetic" and key in SYNTHETIC:
        name, func, target, _, _ = SYNTHETIC[key]
        n = 2000 if rows is None else rows
        if not MIN_ROWS <= n <= MAX_ROWS:
            raise LabError("Rows must be between %d and %d." % (MIN_ROWS, MAX_ROWS))
        path = ROOT / LIBRARIES[key][0] / "dataset.py"
        spec = importlib.util.spec_from_file_location("lab_dataset_" + key, str(path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, func)(n_samples=n, random_state=seed), name, target
    if kind == "upload":
        check_id(key)
        path = UPLOADS_DIR / (key + ".csv")
        if not path.exists():
            raise LabError("This uploaded file no longer exists.")
        df = _parse_csv(path.read_bytes())
        if rows is not None:
            if not MIN_ROWS <= rows <= len(df):
                raise LabError("Rows must be between %d and %d." % (MIN_ROWS, len(df)))
            df = df.sample(n=rows, random_state=seed).reset_index(drop=True)
        return df, read_json(UPLOADS_DIR / (key + ".json"))["name"], None
    raise LabError("Unknown dataset.")


def _is_numeric(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def likely_id(name, series):
    """A hint for the user, who decides whether to drop the column."""
    values = series.dropna()
    if values.empty or pd.api.types.is_float_dtype(values):
        return False
    unique = values.nunique() / len(values)
    named_id = bool(re.search(r"(^|_|\b)(id|uuid|guid)$", name.lower()))
    return (named_id and unique > 0.5) or (not _is_numeric(series) and unique > 0.95)


def suggest_task(series):
    n = series.nunique()
    if n == 2:
        return "binary"
    if _is_numeric(series) and n > MAX_CLASSES:
        return "regression"
    return "multiclass" if 2 < n <= MAX_CLASSES else None


def preview(ref, rows=None, seed=42):
    df, name, target = load_dataset(ref, rows, seed)
    columns = []
    for col in df.columns:
        s = df[col]
        info = {"name": col, "kind": "numeric" if _is_numeric(s) else "categorical",
                "missing": int(s.isna().sum()), "unique": int(s.nunique()),
                "likely_id": likely_id(col, s), "suggested_task": suggest_task(s)}
        if info["kind"] == "numeric" and s.notna().any():
            info.update(min=float(s.min()), max=float(s.max()), mean=float(s.mean()))
        columns.append(info)
    head = df.head(20).astype(object)
    sample = json.loads(head.where(head.notna(), None).to_json(orient="records"))
    return {"ref": ref, "name": name, "target": target, "rows": len(df), "columns": columns, "sample": sample}


def create_split(ref, target, task, drop=None, rows=None, test_size=0.2, seed=42):
    """Create a locked split. The same choices and data always give the same split ID."""
    drop = sorted(set(drop or []))
    if task not in TASKS:
        raise LabError("Task must be one of: %s" % ", ".join(TASKS))
    if not 0.1 <= test_size <= 0.5:
        raise LabError("Test size must be between 0.1 and 0.5.")
    df, name, _ = load_dataset(ref, rows, seed)
    if target not in df.columns:
        raise LabError("Unknown target column.")
    if target in drop:
        raise LabError("The target column can't be dropped.")
    unknown = [c for c in drop if c not in df.columns]
    if unknown:
        raise LabError("Unknown columns to drop: %s" % ", ".join(unknown))

    notes = []
    missing_target = int(df[target].isna().sum())
    if missing_target:
        df = df[df[target].notna()].reset_index(drop=True)
        notes.append("%d rows without a target value were removed." % missing_target)
    if len(df) < MIN_ROWS:
        raise LabError("At least %d rows with a target value are needed." % MIN_ROWS)
    df = df.drop(columns=drop)
    features = [c for c in df.columns if c != target]
    if not features:
        raise LabError("At least one feature column is needed.")

    classes, stratify = None, None
    if task == "regression":
        if not _is_numeric(df[target]):
            raise LabError("Regression needs a numeric target.")
        if not np.isfinite(df[target].astype(float)).all():
            raise LabError("The target contains infinite values.")
        if df[target].nunique() < 2:
            raise LabError("The target always has the same value.")
    else:
        df[target] = df[target].astype(str)
        counts = df[target].value_counts()
        classes = sorted(counts.index.tolist())
        if task == "binary" and len(classes) != 2:
            raise LabError("Binary classification needs exactly 2 classes; this target has %d." % len(classes))
        if task == "multiclass" and not 3 <= len(classes) <= MAX_CLASSES:
            raise LabError("Multiclass needs 3 to %d classes; this target has %d." % (MAX_CLASSES, len(classes)))
        if counts.min() < MIN_PER_CLASS:
            raise LabError("Each class needs at least %d rows; '%s' has %d."
                           % (MIN_PER_CLASS, counts.idxmin(), counts.min()))
        stratify = df[target]

    train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=test_size, random_state=seed,
                                           stratify=stratify)
    train = df.iloc[np.sort(train_idx)]
    test = df.iloc[np.sort(test_idx)]

    # Column types and typical values come from the training rows only.
    schema = []
    for col in features:
        s = train[col]
        if s.notna().sum() == 0:
            raise LabError("Column '%s' is empty in the training data. Please drop it." % col)
        if _is_numeric(df[col]):
            if np.isinf(df[col].astype(float)).any():
                raise LabError("Column '%s' contains infinite values." % col)
            schema.append({"name": col, "kind": "numeric", "typical": float(s.median())})
        else:
            schema.append({"name": col, "kind": "categorical",
                           "typical": str(s.dropna().astype(str).mode().iloc[0])})
        if likely_id(col, df[col]):
            notes.append("'%s' looks like an ID column. Keeping it can make results misleading." % col)
    overlap = len(test[features].astype(str).merge(train[features].astype(str).drop_duplicates(), how="inner"))
    if overlap:
        notes.append("%d test rows have the same feature values as a training row, which can make the "
                     "test score too optimistic." % overlap)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SPLITS_DIR / ("tmp-" + new_id())
    tmp.mkdir()
    try:
        train.to_csv(tmp / "train.csv", index=False)
        test.to_csv(tmp / "test.csv", index=False)
        hashes = {"train": file_hash(tmp / "train.csv"), "test": file_hash(tmp / "test.csv")}
        key, _, dataset_key = ref.partition(":")
        signal = None
        if key == "synthetic":
            used, related = SYNTHETIC[dataset_key][3:]
            if target == SYNTHETIC[dataset_key][2]:
                signal = {"used_in_formula": [c for c in used if c in features],
                          "related_columns": [c for c in related if c in features]}
        meta = {"dataset": ref, "dataset_name": name, "target": target, "task": task, "classes": classes,
                "features": schema, "dropped": drop, "seed": seed, "test_size": test_size,
                "rows": {"train": len(train), "test": len(test)}, "hashes": hashes, "notes": notes,
                "known_signal": signal}
        split_id = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:12]
        final = split_dir(split_id)
        if final.exists():
            return read_json(final / "split.json")
        meta.update(id=split_id, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        write_json(tmp / "split.json", meta)
        tmp.rename(final)
        return meta
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def get_split(split_id):
    path = split_dir(split_id) / "split.json"
    if not path.exists():
        raise LabError("Unknown split.")
    return read_json(path)


def list_splits():
    if not SPLITS_DIR.exists():
        return []
    splits = [read_json(p) for p in SPLITS_DIR.glob("[0-9a-f]*/split.json")]
    return sorted(splits, key=lambda s: s["created"], reverse=True)
