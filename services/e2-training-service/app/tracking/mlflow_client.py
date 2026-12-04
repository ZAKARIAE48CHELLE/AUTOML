import logging
import os
import uuid
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Silence MLflow hints and allow file store if ever used
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

# Configurable MLflow Tracking URI
# Defaults to SQLite tracking database 'sqlite:///./mlflow_tracking.db'
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///./mlflow_tracking.db")


def get_tracking_uri() -> str:
    return MLFLOW_TRACKING_URI


def check_mlflow_health() -> Dict[str, Any]:
    """Checks whether the configured MLflow tracking server or directory is accessible."""
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.tracking.MlflowClient()
        # Ping by listing experiments (safe read-only check)
        client.search_experiments(max_results=1)
        return {
            "status": "ready",
            "tracking_uri": MLFLOW_TRACKING_URI
        }
    except Exception as e:
        logger.warning(f"MLflow health check warning (using local fallback): {e}")
        return {
            "status": "degraded",
            "tracking_uri": MLFLOW_TRACKING_URI,
            "warning": str(e)
        }


def log_training_run(
    project_id: str,
    run_id: str,
    model_id: str,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    tags: Optional[Dict[str, str]] = None,
    artifact_path: Optional[str] = None
) -> str:
    """
    Logs hyperparameters, metrics, tags, and model artifacts to MLflow.
    Gracefully catches any network/server failures so model training never crashes.
    Returns the real or fallback MLflow run ID.
    """
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

        # Set or create experiment per project
        exp_name = f"ai_studio_{project_id}"
        exp = mlflow.get_experiment_by_name(exp_name)
        if exp is None:
            exp_id = mlflow.create_experiment(exp_name)
        else:
            exp_id = exp.experiment_id

        run_tags = {
            "service": "e2-training-service",
            "project_id": project_id,
            "model_id": model_id,
            "run_id": run_id,
            **(tags or {})
        }

        with mlflow.start_run(experiment_id=exp_id, run_name=f"{model_id}_{run_id}", tags=run_tags) as active_run:
            mlflow_run_id = active_run.info.run_id

            # Log parameters (flatten nested dictionaries if any)
            flat_params: Dict[str, Any] = {}
            for k, v in params.items():
                if isinstance(v, (int, float, str, bool)):
                    flat_params[k] = v
                else:
                    flat_params[k] = str(v)
            if flat_params:
                mlflow.log_params(flat_params)

            # Log metrics
            numeric_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics)

            # Log model artifact if exists
            if artifact_path and os.path.isfile(artifact_path):
                mlflow.log_artifact(artifact_path, artifact_path="model")

            logger.info(f"Successfully logged experiment run to MLflow (run_id={mlflow_run_id})")
            return mlflow_run_id

    except Exception as e:
        fallback_id = f"mlflow_local_{uuid.uuid4().hex[:8]}"
        logger.warning(f"Could not log to MLflow server ({e}); using fallback ID: {fallback_id}")
        return fallback_id
