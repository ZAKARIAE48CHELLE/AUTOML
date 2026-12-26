import hashlib
import importlib.util
import inspect
import logging
import os
import sys
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, LocalOutlierFactor
from sklearn.svm import LinearSVR, OneClassSVM, SVC

try:
    from .metrics import (
        compute_anomaly_metrics,
        compute_classification_metrics,
        compute_clustering_metrics,
        compute_extra_metrics,
        compute_regression_metrics,
    )
    from .dl_models import (
        PyTorchMLPClassifier,
        PyTorchMLPRegressor,
        TabPFNTabularEstimator,
        export_model_to_onnx,
    )
except (ImportError, ValueError):
    from engine.metrics import (
        compute_anomaly_metrics,
        compute_classification_metrics,
        compute_clustering_metrics,
        compute_extra_metrics,
        compute_regression_metrics,
    )
    from engine.dl_models import (
        PyTorchMLPClassifier,
        PyTorchMLPRegressor,
        TabPFNTabularEstimator,
        export_model_to_onnx,
    )

_PREP_ENV = os.getenv("PREP_DIR")
_trainer_parents = Path(__file__).resolve().parents
_PREP_DIR = (
    Path(_PREP_ENV)
    if _PREP_ENV
    else ((_trainer_parents[4] if len(_trainer_parents) > 4 else _trainer_parents[-1]) / "packages" / "prep")
)
for _p in [str(_PREP_DIR / "py"), str(_PREP_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aistudio_prep import build_preprocessor

logger = logging.getLogger(__name__)


ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", Path(__file__).resolve().parents[2] / "artifacts"))
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

_OPTIONAL_PKG_MODELS: Dict[str, str] = {
    "mlp": "torch",  # PyTorchMLP*: listed as available only when torch is installed
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "tabnet": "pytorch_tabnet",
    "autogluon_tabular": "autogluon.tabular",
}

SUPPORTED_CORE_MODELS = {
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
    "adaboost",
    "knn",
    "linear_regression",
    "ridge",
    "linear_svm",
    "naive_bayes",
    "tabpfn",
    "kmeans",
    "gaussian_mixture",
    "dbscan",
    "agglomerative",
    "isolation_forest",
    "local_outlier_factor",
    "one_class_svm",
}


def is_model_available(model_id: str) -> bool:
    """Returns True if model_id is wired in trainer.py and its dependencies are installed."""
    if model_id in SUPPORTED_CORE_MODELS:
        return True
    pkg = _OPTIONAL_PKG_MODELS.get(model_id)
    if pkg is not None:
        return importlib.util.find_spec(pkg.split(".")[0]) is not None
    return False


def _instantiate_filtered(cls: Any, params: Dict[str, Any], seed: int) -> Any:
    """Instantiates an sklearn-compatible estimator filtering params to accepted __init__ kwargs."""
    sig = inspect.signature(cls.__init__)
    accepted = set(sig.parameters) - {"self"}
    has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered = dict(params) if has_kwargs else {k: v for k, v in params.items() if k in accepted}
    if "random_state" in accepted:
        filtered.setdefault("random_state", seed)
    return cls(**filtered)


def _build_custom_estimator(model_id: str, task: str, params: Dict[str, Any], seed: int) -> Any:
    """Instantiates an Admin-declared custom model using matching sklearn estimators."""
    from sklearn.ensemble import (
        BaggingClassifier,
        BaggingRegressor,
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
    )
    from sklearn.linear_model import ElasticNet, Lasso, SGDClassifier, SGDRegressor
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    if task == "clustering":
        return _instantiate_filtered(KMeans, {"n_clusters": 3, **params}, seed)
    if task == "anomaly_detection":
        return _instantiate_filtered(IsolationForest, params, seed)

    is_clf = task in ("classification", "text_classification")
    custom_map: Dict[str, Any] = {
        "extra_trees": ExtraTreesClassifier if is_clf else ExtraTreesRegressor,
        "decision_tree": DecisionTreeClassifier if is_clf else DecisionTreeRegressor,
        "hist_gradient_boosting": HistGradientBoostingClassifier if is_clf else HistGradientBoostingRegressor,
        "bagging": BaggingClassifier if is_clf else BaggingRegressor,
        "sgd": SGDClassifier if is_clf else SGDRegressor,
        "elastic_net": ElasticNet,
        "lasso": Lasso,
        "svc": SVC,
        "svr": SVR,
    }
    cls = custom_map.get(model_id) or (HistGradientBoostingClassifier if is_clf else HistGradientBoostingRegressor)
    return _instantiate_filtered(cls, params, seed)


def get_estimator(
    model_id: str,
    task: str = "classification",
    params: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    allow_custom: bool = False,
) -> Any:
    """Instantiates an ML/DL estimator for the requested model_id and task."""
    params = params.copy() if params else {}
    params.pop("cv_folds", None)

    is_classification = task in ("classification", "text_classification")

    if model_id == "logistic_regression":
        params.setdefault("random_state", seed)
        params.setdefault("max_iter", 500)
        return LogisticRegression(**params)

    elif model_id == "random_forest":
        params.setdefault("random_state", seed)
        params.setdefault("n_estimators", 100)
        return RandomForestClassifier(**params) if is_classification else RandomForestRegressor(**params)

    elif model_id == "gradient_boosting":
        params.setdefault("random_state", seed)
        params.setdefault("n_estimators", 100)
        return GradientBoostingClassifier(**params) if is_classification else GradientBoostingRegressor(**params)

    elif model_id == "adaboost":
        params.setdefault("random_state", seed)
        params.setdefault("n_estimators", 50)
        return AdaBoostClassifier(**params) if is_classification else AdaBoostRegressor(**params)

    elif model_id == "knn":
        params.setdefault("n_neighbors", 5)
        return KNeighborsClassifier(**params) if is_classification else KNeighborsRegressor(**params)

    elif model_id == "linear_regression":
        return LinearRegression(**params)

    elif model_id == "ridge":
        params.setdefault("random_state", seed)
        return Ridge(**params)

    elif model_id == "linear_svm":
        if is_classification:
            params.setdefault("kernel", "linear")
            params.setdefault("probability", True)
            params.setdefault("random_state", seed)
            return SVC(**params)
        params.setdefault("random_state", seed)
        return LinearSVR(**params)

    elif model_id == "naive_bayes":
        if task == "text_classification":  # TF-IDF output is sparse, which GaussianNB refuses
            return _instantiate_filtered(BernoulliNB, params, seed)
        return GaussianNB(**params)

    elif model_id == "xgboost":
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ValueError("Le package 'xgboost' n'est pas installé.") from exc
        params.setdefault("random_state", seed)
        return xgb.XGBClassifier(**params) if is_classification else xgb.XGBRegressor(**params)

    elif model_id == "lightgbm":
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ValueError("Le package 'lightgbm' n'est pas installé.") from exc
        params.setdefault("random_state", seed)
        params.setdefault("verbose", -1)
        return lgb.LGBMClassifier(**params) if is_classification else lgb.LGBMRegressor(**params)

    elif model_id == "catboost":
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
        except ImportError as exc:
            raise ValueError("Le package 'catboost' n'est pas installé.") from exc
        params.setdefault("random_seed", seed)
        params.setdefault("verbose", 0)
        return CatBoostClassifier(**params) if is_classification else CatBoostRegressor(**params)

    elif model_id == "tabnet":
        try:
            from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor
        except ImportError as exc:
            raise ValueError("Le package 'pytorch_tabnet' n'est pas installé.") from exc
        params.setdefault("seed", seed)
        params.setdefault("verbose", 0)
        return TabNetClassifier(**params) if is_classification else TabNetRegressor(**params)

    elif model_id == "autogluon_tabular":
        raise ValueError("autogluon_tabular requiert l'installation optionnelle d'autogluon.tabular.")

    # PyTorch Tabular Deep Learning MLP (Gate G-DL)
    elif model_id == "mlp":
        if is_classification:
            return PyTorchMLPClassifier(
                hidden_layers=params.get("hidden_layers", "128,64"),
                epochs=int(params.get("epochs", 30)),
                lr=float(params.get("lr", 0.001)),
                batch_size=int(params.get("batch_size", 32)),
                dropout=float(params.get("dropout", 0.1)),
                seed=seed
            )
        else:
            return PyTorchMLPRegressor(
                hidden_layers=params.get("hidden_layers", "128,64"),
                epochs=int(params.get("epochs", 30)),
                lr=float(params.get("lr", 0.001)),
                batch_size=int(params.get("batch_size", 32)),
                dropout=float(params.get("dropout", 0.1)),
                seed=seed
            )

    # Tabular Foundation Model (TabPFN)
    elif model_id == "tabpfn":
        return TabPFNTabularEstimator(seed=seed)

    # Clustering models
    elif model_id == "kmeans":
        params.setdefault("n_clusters", 3)
        params.setdefault("random_state", seed)
        params.setdefault("n_init", "auto")
        return KMeans(**params)

    elif model_id == "gaussian_mixture":
        params.setdefault("n_components", 3)
        params.setdefault("random_state", seed)
        return GaussianMixture(**params)

    elif model_id == "dbscan":
        params.setdefault("eps", 0.5)
        params.setdefault("min_samples", 5)
        return DBSCAN(**params)

    elif model_id == "agglomerative":
        params.setdefault("n_clusters", 3)
        return AgglomerativeClustering(**params)

    # Anomaly detection models
    elif model_id == "isolation_forest":
        params.setdefault("random_state", seed)
        return IsolationForest(**params)

    elif model_id == "local_outlier_factor":
        params.setdefault("novelty", True)
        return LocalOutlierFactor(**params)

    elif model_id == "one_class_svm":
        return OneClassSVM(**params)

    if allow_custom:
        return _build_custom_estimator(model_id, task, params, seed)

    raise ValueError(f"Unsupported model_id: {model_id}")


def _evaluate_supervised(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    task: str,
    extra_metrics: Optional[List[str]] = None,
) -> Dict[str, float]:
    preds = estimator.predict(X)
    if task in ("classification", "text_classification"):
        probs = None
        if hasattr(estimator, "predict_proba"):
            try:
                probs = estimator.predict_proba(X)
            except Exception:
                probs = None
        res = compute_classification_metrics(y, preds, probs)
    else:
        res = compute_regression_metrics(y, preds)
    if extra_metrics:
        res.update(compute_extra_metrics(y, preds, task, extra_metrics))
    return res


def _index_rows(X: Any, idx: np.ndarray) -> Any:
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


def _run_cross_validation(
    model_id: str,
    X: Any,
    y: np.ndarray,
    task: str,
    params: Optional[Dict[str, Any]],
    seed: int,
    cv_folds: int,
    preprocessor: Any = None,
    allow_custom: bool = False,
) -> Optional[Dict[str, float]]:
    if cv_folds <= 1 or task not in ("classification", "regression"):
        return None
    if len(X) < cv_folds:
        return None

    splitter = (
        StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        if task == "classification"
        else KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    )

    fold_scores: Dict[str, List[float]] = {}
    for tr_idx, va_idx in splitter.split(X, y):
        X_tr, X_va = _index_rows(X, tr_idx), _index_rows(X, va_idx)
        est = get_estimator(model_id=model_id, task=task, params=params, seed=seed, allow_custom=allow_custom)
        if preprocessor is not None:
            fold_est: Any = Pipeline([("prep", clone(preprocessor)), ("model", est)])
        else:
            fold_est = est
        fold_est.fit(X_tr, y[tr_idx])
        m = _evaluate_supervised(fold_est, X_va, y[va_idx], task)
        for k, v in m.items():
            fold_scores.setdefault(k, []).append(float(v))

    return {k: round(float(np.std(vals)), 4) for k, vals in fold_scores.items() if vals}


def train_model(
    model_id: str,
    X_train: Any,
    y_train: np.ndarray,
    X_val: Any,
    y_val: np.ndarray,
    task: str = "classification",
    params: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    run_id: str = "run_default",
    cv_folds: int = 1,
    preprocessor: Any = None,
    allow_custom: bool = False,
    extra_metrics: Optional[List[str]] = None,
    input_schema: Optional[List[Dict[str, Any]]] = None,
    class_labels: Optional[List[str]] = None,
    precision_k: int = 50,
) -> Dict[str, Any]:
    """Trains a model on training data, validates on validation data, and serializes artifact."""
    start_time = time.time()
    effective_cv = int((params or {}).get("cv_folds", cv_folds))

    base_estimator = get_estimator(model_id=model_id, task=task, params=params, seed=seed, allow_custom=allow_custom)
    can_pipeline = hasattr(base_estimator, "predict")
    estimator: Any = (
        Pipeline([("prep", clone(preprocessor)), ("model", base_estimator)])
        if (preprocessor is not None and can_pipeline)
        else base_estimator
    )
    diagnostics: Dict[str, Any] = {}
    metrics_std: Optional[Dict[str, float]] = None

    if task == "clustering":
        if hasattr(estimator, "predict"):
            estimator.fit(X_train)
            train_labels = estimator.predict(X_train)
            val_labels = estimator.predict(X_val)
            X_val_eval = estimator.named_steps["prep"].transform(X_val) if isinstance(estimator, Pipeline) else X_val
            X_tr_eval = estimator.named_steps["prep"].transform(X_train) if isinstance(estimator, Pipeline) else X_train
        else:
            prep_fit = clone(preprocessor).fit(X_train) if preprocessor is not None else None
            X_tr_eval = prep_fit.transform(X_train) if prep_fit is not None else X_train
            X_val_eval = prep_fit.transform(X_val) if prep_fit is not None else X_val
            train_labels = estimator.fit_predict(X_tr_eval)
            val_labels = estimator.fit_predict(X_val_eval)
        val_metrics = compute_clustering_metrics(X_val_eval, val_labels)
        train_metrics = compute_clustering_metrics(X_tr_eval, train_labels)
        diagnostics["n_clusters_val"] = int(len(set(val_labels) - {-1}))

    elif task == "anomaly_detection":
        estimator.fit(X_train)
        train_labels = estimator.predict(X_train)
        val_labels = estimator.predict(X_val)
        train_scores = estimator.decision_function(X_train) if hasattr(estimator, "decision_function") else None
        val_scores = estimator.decision_function(X_val) if hasattr(estimator, "decision_function") else None
        val_metrics = compute_anomaly_metrics(X_val, val_labels, val_scores, y_val, precision_k)
        train_metrics = compute_anomaly_metrics(X_train, train_labels, train_scores, y_train, precision_k)
        setattr(estimator, "_aistudio_precision_k", precision_k)  # the final test uses the same k

    else:
        estimator.fit(X_train, y_train)
        train_pred = estimator.predict(X_train)
        val_pred = estimator.predict(X_val)
        val_metrics = _evaluate_supervised(estimator, X_val, y_val, task, extra_metrics=extra_metrics)
        train_metrics = (
            compute_classification_metrics(y_train, train_pred)
            if task in ("classification", "text_classification")
            else compute_regression_metrics(y_train, train_pred)
        )
        metrics_std = _run_cross_validation(
            model_id, X_train, y_train, task, params, seed, effective_cv, preprocessor=preprocessor, allow_custom=allow_custom
        )
        if task in ("classification", "text_classification"):
            try:
                diagnostics["confusion_matrix"] = confusion_matrix(y_val, val_pred).tolist()
            except Exception:
                pass

    inner_est = estimator.named_steps["model"] if isinstance(estimator, Pipeline) else estimator
    if hasattr(inner_est, "feature_importances_"):
        diagnostics["feature_importances"] = [round(float(v), 4) for v in inner_est.feature_importances_]

    duration_s = round(time.time() - start_time, 3)

    if input_schema is not None:
        setattr(estimator, "_aistudio_input_schema", input_schema)
    if class_labels and task in ("classification", "text_classification"):
        setattr(estimator, "_aistudio_classes", list(class_labels))

    artifact_filename = f"{run_id}_{model_id}.joblib"
    artifact_path = ARTIFACTS_DIR / artifact_filename
    joblib.dump(estimator, artifact_path)

    onnx_path = None
    if hasattr(inner_est, "network_") and inner_est.network_ is not None:
        try:
            onnx_file = ARTIFACTS_DIR / f"{run_id}_{model_id}.onnx"
            X_onnx_sample = estimator.named_steps["prep"].transform(X_train) if isinstance(estimator, Pipeline) else X_train
            onnx_path = export_model_to_onnx(inner_est, input_dim=X_onnx_sample.shape[1], output_path=onnx_file)
        except Exception as e:
            logger.warning(f"Could not export ONNX companion for {model_id}: {e}")

    with open(artifact_path, "rb") as f:
        checksum = f"sha256:{hashlib.sha256(f.read()).hexdigest()}"

    res: Dict[str, Any] = {
        "estimator": estimator,
        "metrics": val_metrics,
        "train_metrics": train_metrics,
        "metrics_std": metrics_std,
        "diagnostics": diagnostics,
        "duration_s": duration_s,
        "artifact_path": str(artifact_path),
        "artifact_filename": artifact_filename,
        "checksum": checksum,
    }
    if onnx_path:
        res["onnx_path"] = onnx_path
    return res


# shortcut: synthetic data until E1 stores full datasets and split partitions; then load the split's rows instead.
SYNTH_DEV_ROWS, SYNTH_TEST_ROWS = 200, 60


def synthetic_dataset(task: str, seed: int, part: str = "dev") -> tuple:
    """One draw of DEV+TEST rows per (task, seed). 'dev' rows are for training/validation; the 'test' rows are sealed
    and only ever read by the final evaluation, so the final score is measured on data the model never saw."""
    n = SYNTH_DEV_ROWS + SYNTH_TEST_ROWS
    if task in ("classification", "text_classification"):
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=n, n_features=6, n_informative=4, random_state=seed)
    elif task in ("clustering", "anomaly_detection"):
        from sklearn.datasets import make_blobs
        X, y = make_blobs(n_samples=n, n_features=6, centers=3 if task == "clustering" else 1, random_state=seed)
    else:
        from sklearn.datasets import make_regression
        X, y = make_regression(n_samples=n, n_features=6, n_informative=4, random_state=seed)
    return (X[:SYNTH_DEV_ROWS], y[:SYNTH_DEV_ROWS]) if part == "dev" else (X[SYNTH_DEV_ROWS:], y[SYNTH_DEV_ROWS:])


NUMERIC_DTYPES = ("int", "float", "bool")
BOOL_VALUES = {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "yes": 1.0, "no": 0.0}
UNSUPERVISED = ("clustering", "anomaly_detection")


def _e1_url() -> str:
    return os.getenv("E1_SERVICE_URL", "").rstrip("/")


def _fetch_split(split_id: Optional[str]) -> Optional[Dict[str, Any]]:
    """E1's split and its dataset schema, or None when E1 isn't configured or doesn't know the split (synthetic data then).
    Any other E1 failure raises: training on the wrong data silently is worse than a failed job."""
    import httpx
    if not _e1_url() or not split_id:
        return None
    r = httpx.get(f"{_e1_url()}/splits/{split_id}", timeout=10)
    if r.status_code == 404:
        logger.warning("Split %s inconnu de E1 : données synthétiques utilisées.", split_id)
        return None
    r.raise_for_status()
    split = r.json()
    v = httpx.get(f"{_e1_url()}/dataset-versions/{split['dataset_version_id']}", timeout=10)
    v.raise_for_status()
    return {**split, "schema": v.json().get("schema", [])}


def _fetch_preprocess_spec(preprocess_spec_id: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    """Fetches E1 PreprocessSpec steps if E1_SERVICE_URL and preprocess_spec_id are set."""
    import httpx
    if not _e1_url() or not preprocess_spec_id:
        return None
    r = httpx.get(f"{_e1_url()}/preprocessing/specs/{preprocess_spec_id}", timeout=10)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json().get("steps") or []


def _anomaly_labels(split: Dict[str, Any], df: Any, target: Optional[str]) -> np.ndarray:
    """Optional label of an anomaly split, only read to evaluate: 1 = anomaly (the rarer of the two values), nan = not labelled.
    Zeros without a two-valued label: the label-based metrics are then left out."""
    shares = {str(d["label"]): float(d.get("train") or 0) for d in split.get("target_distribution") or []}
    if not target or target not in df.columns or len(shares) != 2:
        return np.zeros(len(df))
    rare = min(sorted(shares, reverse=True), key=lambda label: shares[label])
    return df[target].map({label: float(label == rare) for label in shares}).to_numpy(dtype=float)


def _split_part_xy(
    split: Dict[str, Any],
    part: str,
    task: str,
    target: Optional[str],
    raw_df: bool = False,
) -> tuple:
    """Rows of one partition as (X matrix or DataFrame, y). Feature columns and class labels come from E1's schema
    and split metadata, not from the partition, so train, validation and test always line up."""
    import io
    import httpx
    import pandas as pd
    r = httpx.get(f"{_e1_url()}/splits/{split['id']}/data", params={"part": part}, timeout=120)
    if r.status_code >= 400:
        raise RuntimeError(f"E1 /splits/{split['id']}/data?part={part} : {r.status_code} {r.text[:200]}")
    df = pd.read_csv(io.StringIO(r.text), dtype=str, keep_default_na=False, na_values=[""])
    target = (split.get("split_spec") or {}).get("target") or target
    if task not in UNSUPERVISED and (not target or target not in df.columns):
        raise ValueError(f"Colonne cible introuvable dans le split {split['id']} : {target!r}")
    dtypes = {c["name"]: c["dtype"] for c in split["schema"]}

    if raw_df:
        feat_cols = [c for c in dtypes if c != target and c in df.columns]
        X_df = pd.DataFrame(
            {
                c: (
                    df[c].str.lower().map(BOOL_VALUES)
                    if dtypes[c] == "bool"
                    else (pd.to_numeric(df[c], errors="coerce") if dtypes[c] in NUMERIC_DTYPES else df[c])
                )
                for c in feat_cols
            }
        )
        if task in UNSUPERVISED:
            return X_df, _anomaly_labels(split, df, target) if task == "anomaly_detection" else np.zeros(len(X_df))
        if task in ("classification", "text_classification"):
            labels = sorted(str(d["label"]) for d in split.get("target_distribution") or []) or sorted(df[target].dropna().unique())
            keep = df[target].isin(labels).to_numpy()
            return X_df.loc[keep].reset_index(drop=True), df[target][keep].map({l: i for i, l in enumerate(labels)}).to_numpy(dtype=int)
        y = pd.to_numeric(df[target], errors="coerce")
        keep = y.notna().to_numpy()
        return X_df.loc[keep].reset_index(drop=True), y.to_numpy(dtype=float)[keep]

    cols = [c for c, t in dtypes.items() if t in NUMERIC_DTYPES and c != target and c in df.columns]
    if not cols:
        raise ValueError(f"Aucune colonne numérique exploitable dans le split {split['id']}.")
    X = pd.DataFrame({c: df[c].str.lower().map(BOOL_VALUES) if dtypes[c] == "bool" else pd.to_numeric(df[c], errors="coerce")
                      for c in cols})
    X = X.fillna(X.median()).fillna(0.0)
    if task in UNSUPERVISED:
        return X.to_numpy(dtype=float), _anomaly_labels(split, df, target) if task == "anomaly_detection" else np.zeros(len(X))
    if task in ("classification", "text_classification"):
        labels = sorted(str(d["label"]) for d in split.get("target_distribution") or []) or sorted(df[target].dropna().unique())
        keep = df[target].isin(labels).to_numpy()
        return X.to_numpy(dtype=float)[keep], df[target][keep].map({l: i for i, l in enumerate(labels)}).to_numpy(dtype=int)
    y = pd.to_numeric(df[target], errors="coerce")
    keep = y.notna().to_numpy()
    return X.to_numpy(dtype=float)[keep], y.to_numpy(dtype=float)[keep]


def get_split_metadata(split: Optional[Dict[str, Any]], target: Optional[str] = None) -> tuple[Optional[List[Dict[str, Any]]], Optional[List[str]]]:
    """Extracts raw feature input_schema and sorted class labels from E1 split metadata."""
    if split is None:
        return None, None
    effective_target = (split.get("split_spec") or {}).get("target") or target
    raw_schema = [
        {"name": c["name"], "dtype": c["dtype"], "nullable": bool(c.get("nullable", True))}
        for c in (split.get("schema") or [])
        if c.get("name") and c["name"] != effective_target
    ]
    labels = sorted(str(d["label"]) for d in (split.get("target_distribution") or []) if "label" in d)
    return (raw_schema or None), (labels or None)


def build_split_preprocessor(split: Optional[Dict[str, Any]], preprocess_spec_id: Optional[str], target: Optional[str]) -> Any:
    """Returns an unfitted packages/prep ColumnTransformer when an E1 split is used, else None."""
    if split is None:
        return None
    steps = _fetch_preprocess_spec(preprocess_spec_id)
    effective_target = (split.get("split_spec") or {}).get("target") or target
    dtypes = {c["name"]: c["dtype"] for c in split.get("schema", [])}
    feat_cols = [c for c in dtypes if c != effective_target]
    return build_preprocessor(steps=steps, feature_columns=feat_cols, dtypes=dtypes)


def load_train_val(
    split_id: Optional[str],
    task: str,
    seed: int,
    target: Optional[str] = None,
    preprocess_spec_id: Optional[str] = None,
) -> tuple:
    """(X_train, y_train, X_val, y_val): E1's train and validation partitions of split_id, or the synthetic draw cut 70/30
    when E1 has no such split."""
    split = _fetch_split(split_id)
    if split is None:
        X, y = synthetic_dataset(task, seed)
        cut = int(len(X) * 0.7)
        return X[:cut], y[:cut], X[cut:], y[cut:]
    X_train, y_train = _split_part_xy(split, "train", task, target, raw_df=True)
    X_val, y_val = _split_part_xy(split, "validation", task, target, raw_df=True)
    if len(X_val) == 0:  # val_ratio 0: hold out the tail of train so validation metrics still exist
        cut = max(1, int(len(X_train) * 0.8))
        X_train, y_train, X_val, y_val = (
            _index_rows(X_train, np.arange(cut)),
            y_train[:cut],
            _index_rows(X_train, np.arange(cut, len(X_train))),
            y_train[cut:],
        )
    return X_train, y_train, X_val, y_val


def load_test(split_id: Optional[str], task: str, seed: int) -> tuple:
    split = _fetch_split(split_id)
    return synthetic_dataset(task, seed, part="test") if split is None else _split_part_xy(split, "test", task, None, raw_df=True)


def evaluate_on_test(
    estimator: Any,
    task: str,
    seed: int,
    split_id: Optional[str] = None,
    extra_metrics: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Scores a trained estimator on the sealed test partition of its split (synthetic test rows without E1)."""
    X, y = load_test(split_id, task, seed)
    if task == "clustering":
        labels = estimator.predict(X) if hasattr(estimator, "predict") else estimator.fit_predict(X)
        X_eval = estimator.named_steps["prep"].transform(X) if isinstance(estimator, Pipeline) else X
        return compute_clustering_metrics(X_eval, labels)
    if task == "anomaly_detection":
        scores = estimator.decision_function(X) if hasattr(estimator, "decision_function") else None
        return compute_anomaly_metrics(X, estimator.predict(X), scores, y, getattr(estimator, "_aistudio_precision_k", 50))
    return _evaluate_supervised(estimator, X, y, task, extra_metrics=extra_metrics)
