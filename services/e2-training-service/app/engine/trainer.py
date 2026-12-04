import hashlib
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional

import joblib
import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

try:
    from .metrics import compute_classification_metrics, compute_regression_metrics
    from .dl_models import (
        PyTorchMLPClassifier,
        PyTorchMLPRegressor,
        TabPFNTabularEstimator,
        export_model_to_onnx,
    )
except (ImportError, ValueError):
    from engine.metrics import compute_classification_metrics, compute_regression_metrics
    from engine.dl_models import (
        PyTorchMLPClassifier,
        PyTorchMLPRegressor,
        TabPFNTabularEstimator,
        export_model_to_onnx,
    )

logger = logging.getLogger(__name__)


ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", Path(__file__).resolve().parents[2] / "artifacts"))
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def get_estimator(model_id: str, task: str = "classification", params: Optional[Dict[str, Any]] = None, seed: int = 42) -> Any:
    """Instantiates a scikit-learn / gradient boosting estimator with given params."""
    params = params.copy() if params else {}

    # Strip seed if already in params or set it for deterministic runs
    is_classification = (task == "classification")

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

    elif model_id == "knn":
        params.setdefault("n_neighbors", 5)
        return KNeighborsClassifier(**params) if is_classification else KNeighborsRegressor(**params)

    elif model_id == "linear_regression":
        return LinearRegression(**params)

    elif model_id == "ridge":
        params.setdefault("random_state", seed)
        return Ridge(**params)

    # Optional XGBoost integration if available
    elif model_id == "xgboost":
        try:
            import xgboost as xgb
            params.setdefault("random_state", seed)
            return xgb.XGBClassifier(**params) if is_classification else xgb.XGBRegressor(**params)
        except ImportError:
            # Fallback to GradientBoosting
            return GradientBoostingClassifier(**params) if is_classification else GradientBoostingRegressor(**params)

    # Optional LightGBM integration if available
    elif model_id == "lightgbm":
        try:
            import lightgbm as lgb
            params.setdefault("random_state", seed)
            params.setdefault("verbose", -1)
            return lgb.LGBMClassifier(**params) if is_classification else lgb.LGBMRegressor(**params)
        except ImportError:
            # Fallback to GradientBoosting
            return GradientBoostingClassifier(**params) if is_classification else GradientBoostingRegressor(**params)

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

    # Default fallback: RandomForest
    return RandomForestClassifier(random_state=seed, **params) if is_classification else RandomForestRegressor(random_state=seed, **params)


def train_model(
    model_id: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    task: str = "classification",
    params: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    run_id: str = "run_default"
) -> Dict[str, Any]:
    """Trains a model on training data, validates on validation data, and serializes artifact."""
    start_time = time.time()

    estimator = get_estimator(model_id=model_id, task=task, params=params, seed=seed)
    estimator.fit(X_train, y_train)

    train_pred = estimator.predict(X_train)
    val_pred = estimator.predict(X_val)

    # Check for probability prediction support
    val_prob = None
    if task == "classification" and hasattr(estimator, "predict_proba"):
        try:
            val_prob = estimator.predict_proba(X_val)
        except Exception:
            val_prob = None

    if task == "classification":
        val_metrics = compute_classification_metrics(y_val, val_pred, val_prob)
        train_metrics = compute_classification_metrics(y_train, train_pred)
    else:
        val_metrics = compute_regression_metrics(y_val, val_pred)
        train_metrics = compute_regression_metrics(y_train, train_pred)

    duration_s = round(time.time() - start_time, 3)

    # Save artifact to disk
    artifact_filename = f"{run_id}_{model_id}.joblib"
    artifact_path = ARTIFACTS_DIR / artifact_filename
    joblib.dump(estimator, artifact_path)

    # Optional ONNX export for sub-millisecond neural inference
    onnx_path = None
    if hasattr(estimator, "network_") and estimator.network_ is not None:
        try:
            onnx_file = ARTIFACTS_DIR / f"{run_id}_{model_id}.onnx"
            onnx_path = export_model_to_onnx(estimator, input_dim=X_train.shape[1], output_path=onnx_file)
        except Exception as e:
            logger.warning(f"Could not export ONNX companion for {model_id}: {e}")

    # Calculate artifact checksum
    with open(artifact_path, "rb") as f:
        checksum = f"sha256:{hashlib.sha256(f.read()).hexdigest()}"

    res = {
        "estimator": estimator,
        "metrics": val_metrics,
        "train_metrics": train_metrics,
        "duration_s": duration_s,
        "artifact_path": str(artifact_path),
        "artifact_filename": artifact_filename,
        "checksum": checksum
    }
    if onnx_path:
        res["onnx_path"] = onnx_path
    return res
