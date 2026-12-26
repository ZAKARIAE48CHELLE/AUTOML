from typing import Any, Dict, List, Optional
import numpy as np
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

try:
    from .metrics import compute_anomaly_metrics, compute_classification_metrics, compute_regression_metrics
    from .trainer import get_estimator
except (ImportError, ValueError):
    from engine.metrics import compute_anomaly_metrics, compute_classification_metrics, compute_regression_metrics
    from engine.trainer import get_estimator

# Mute optuna info logging to avoid cluttering stdout
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Standard metrics that should be minimized
MINIMIZE_METRICS = {"loss", "log_loss", "brier_score", "rmse", "mae", "mse", "mape", "smape", "davies_bouldin"}


def sample_parameters_from_schema(trial: optuna.Trial, params_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Dynamically samples hyperparameter values from the JSON Schema in models.json."""
    sampled: Dict[str, Any] = {}
    props = params_schema.get("properties", {})

    for name, spec in props.items():
        p_type = spec.get("type")
        minimum = spec.get("minimum")
        maximum = spec.get("maximum")

        if p_type == "integer":
            low = int(minimum) if minimum is not None else 1
            high = int(maximum) if maximum is not None else 100
            # Guard against invalid bounds
            if low >= high:
                high = low + 10
            sampled[name] = trial.suggest_int(name, low, high)

        elif p_type == "number":
            low = float(minimum) if minimum is not None else 0.001
            high = float(maximum) if maximum is not None else 100.0
            if low <= 0:
                low = 0.001
            if low >= high:
                high = low * 10.0
            log_scale = (high / low) >= 100.0
            sampled[name] = trial.suggest_float(name, low, high, log=log_scale)

        elif "enum" in spec:
            sampled[name] = trial.suggest_categorical(name, spec["enum"])

        elif p_type == "string":
            if "enum" in spec:
                sampled[name] = trial.suggest_categorical(name, spec["enum"])
            elif name == "hidden_layers":
                sampled[name] = trial.suggest_categorical(name, ["64,32", "128,64", "64,64"])
            elif "default" in spec:
                sampled[name] = spec["default"]

    return sampled


def run_optuna_study(
    model_id: str,
    params_schema: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    task: str = "classification",
    primary_metric: str = "f1",
    n_trials: int = 10,
    timeout_seconds: Optional[int] = 60,
    seed: int = 42,
    fixed_params: Optional[Dict[str, Any]] = None,
    precision_k: int = 50,
) -> Dict[str, Any]:
    """Runs a Bayesian HPO optimization study using Optuna with TPE Sampler."""
    # Resolve metric direction safely without fragile relative imports
    metric_name = primary_metric.lower().strip()
    direction = "minimize" if metric_name in MINIMIZE_METRICS else "maximize"

    sampler = TPESampler(seed=seed)
    pruner = MedianPruner(n_startup_trials=3, n_warmup_steps=2)

    study = optuna.create_study(
        direction=direction,
        sampler=sampler,
        pruner=pruner
    )

    is_classification = (task == "classification")

    def objective(trial: optuna.Trial) -> float:
        # Sample parameters from schema
        params = {**(fixed_params or {}), **sample_parameters_from_schema(trial, params_schema)}

        # Train estimator
        estimator = get_estimator(model_id=model_id, task=task, params=params, seed=seed)
        estimator.fit(X_train, y_train)

        # Predict on validation set
        val_pred = estimator.predict(X_val)

        if is_classification:
            val_prob = None
            if hasattr(estimator, "predict_proba"):
                try:
                    val_prob = estimator.predict_proba(X_val)
                except Exception:
                    val_prob = None
            metrics = compute_classification_metrics(y_val, val_pred, val_prob)
        elif task == "anomaly_detection":
            metrics = compute_anomaly_metrics(X_val, val_pred, estimator.decision_function(X_val), y_val, precision_k)
            if primary_metric not in metrics:
                raise ValueError(f"Optimisation impossible : {primary_metric} demande une étiquette d'anomalie à deux valeurs dans le découpage.")
        else:
            metrics = compute_regression_metrics(y_val, val_pred)

        # Return score for primary_metric
        score = metrics.get(primary_metric)
        if score is None:
            # Fallback metric if primary_metric is not directly in dict
            score = metrics.get("accuracy" if is_classification else "rmse", 0.0)

        # Report to trial for pruning
        trial.report(score, step=1)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

        return float(score)

    study.optimize(objective, n_trials=n_trials, timeout=timeout_seconds)

    # Format trials for study details
    trials_records: List[Dict[str, Any]] = []
    for i, t in enumerate(study.trials, 1):
        if t.value is not None:
            trials_records.append({
                "n": i,
                "value": round(float(t.value), 4),
                "params": t.params,
                "state": t.state.name
            })

    # Safely retrieve best trial and params (in case of prunings/failures)
    best_trial_data = None
    best_params: Dict[str, Any] = {}
    best_value = 0.0
    try:
        if study.best_trial and study.best_trial.value is not None:
            best_params = study.best_params
            best_value = round(float(study.best_value), 4)
            best_trial_data = {
                "n": study.best_trial.number + 1,
                "value": best_value,
                "params": best_params
            }
    except (ValueError, Exception):
        best_params = {}
        best_value = 0.0
        best_trial_data = None

    return {
        "best_params": best_params,
        "best_value": best_value,
        "trials": trials_records,
        "best_trial": best_trial_data
    }
