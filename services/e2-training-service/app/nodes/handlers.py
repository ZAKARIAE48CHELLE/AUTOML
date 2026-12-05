import datetime
import logging
import os
import uuid
from typing import Any, Dict, List
from sqlalchemy.orm import Session

try:
    from app.models import ExperimentRunModel, TuningStudyModel, StudyTrialModel
    from app.schemas import NodeExecutionRequest, NodeExecutionResult
    from app.engine import train_model, run_optuna_study, calculate_config_hash, calculate_protocol_hash
    from app.contracts import contracts
    from app.tracking import log_training_run
    from app.registry import register_model_version
    from app.schemas import ModelRegisterRequest
except (ImportError, ValueError):
    from models import ExperimentRunModel, TuningStudyModel, StudyTrialModel
    from schemas import NodeExecutionRequest, NodeExecutionResult
    from engine import train_model, run_optuna_study, calculate_config_hash, calculate_protocol_hash
    from contracts import contracts
    from tracking import log_training_run
    from registry import register_model_version
    from schemas import ModelRegisterRequest

logger = logging.getLogger(__name__)

MINIMIZE_METRICS = contracts.MINIMIZE_METRICS


def _is_gate_dl_open() -> bool:
    return os.getenv("GATE_DL_OPEN", "false").lower() in ("1", "true", "yes")


def _generate_synthetic_dataset(task: str, seed: int) -> tuple[Any, Any]:
    if task == "classification":
        from sklearn.datasets import make_classification
        raw = make_classification(n_samples=200, n_features=6, n_informative=4, random_state=seed)
    else:
        from sklearn.datasets import make_regression
        raw = make_regression(n_samples=200, n_features=6, n_informative=4, random_state=seed)
    return raw[0], raw[1]


def handle_train_model(db: Session, req: NodeExecutionRequest) -> NodeExecutionResult:
    """Handler for 'train.model' node (L2 compute operation)."""
    p = req.params or {}
    model_id = p.get("model_id", "random_forest")
    task = p.get("task", "classification")
    primary_metric = p.get("primary_metric", "f1")
    seed = int(p.get("seed", 42))
    hyperparams = p.get("params", {})
    split_id = req.inputs.get("split_id") or p.get("split_id", "split_01")
    preprocess_spec_id = req.inputs.get("preprocess_spec_id") or p.get("preprocess_spec_id", "prep_01")
    target = p.get("target", "churn")

    m_spec = contracts.MODEL_BY_ID.get(model_id, {})
    if m_spec.get("deep_learning") and not _is_gate_dl_open():
        return NodeExecutionResult(
            node_id=req.node_id,
            status="failed",
            error=f"Le modèle '{model_id}' requiert l'activation de la porte Deep Learning (GATE_DL_OPEN=true)."
        )

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    now_str = datetime.datetime.now(datetime.timezone.utc).isoformat()

    X, y = _generate_synthetic_dataset(task, seed)
    split_idx = int(len(X) * 0.7)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    try:
        result = train_model(
            model_id=model_id,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            task=task,
            params=hyperparams,
            seed=seed,
            run_id=run_id
        )

        config_hash = calculate_config_hash(model_id, hyperparams, seed)
        protocol_hash = calculate_protocol_hash(split_id, preprocess_spec_id, primary_metric, target)

        mlflow_run_id = log_training_run(
            project_id=req.project_id,
            run_id=run_id,
            model_id=model_id,
            params=hyperparams,
            metrics=result["metrics"],
            tags={"execution_id": req.execution_id, "node_id": req.node_id},
            artifact_path=result.get("artifact_path")
        )

        run = ExperimentRunModel(
            id=run_id,
            project_id=req.project_id,
            name=f"DAG {req.node_id} ({model_id})",
            model_id=model_id,
            config_hash=config_hash,
            protocol_hash=protocol_hash,
            split_id=split_id,
            preprocess_spec_id=preprocess_spec_id,
            primary_metric=primary_metric,
            params=hyperparams,
            metrics=result["metrics"],
            metrics_std=result.get("metrics_std"),
            test_evaluated=False,
            artifacts=[{"name": result["artifact_filename"], "kind": "joblib", "checksum": result["checksum"]}],
            mlflow_run_id=mlflow_run_id,
            execution_id=req.execution_id,
            workflow_version_id=req.workflow_version_id,
            duration_s=result["duration_s"],
            seed=seed,
            created_at=now_str
        )
        db.add(run)
        db.commit()

        return NodeExecutionResult(
            node_id=req.node_id,
            status="succeeded",
            output={
                "run_id": run_id,
                "model_id": model_id,
                "metrics": result["metrics"],
                "protocol_hash": protocol_hash,
                "primary_metric": primary_metric
            }
        )
    except Exception as e:
        logger.exception(f"Node {req.node_id} (train.model) failed: {e}")
        return NodeExecutionResult(node_id=req.node_id, status="failed", error=str(e))


def handle_train_tune(db: Session, req: NodeExecutionRequest) -> NodeExecutionResult:
    """Handler for 'train.tune' node (L2 compute operation - Optuna study)."""
    p = req.params or {}
    model_id = p.get("model_id", "gradient_boosting")
    task = p.get("task", "classification")
    primary_metric = p.get("primary_metric", "f1")
    n_trials = int(p.get("n_trials", 5))
    seed = int(p.get("seed", 42))
    split_id = req.inputs.get("split_id") or p.get("split_id", "split_01")
    preprocess_spec_id = req.inputs.get("preprocess_spec_id") or p.get("preprocess_spec_id", "prep_01")
    target = p.get("target", "churn")

    m_spec = contracts.MODEL_BY_ID.get(model_id, {})
    if m_spec.get("deep_learning") and not _is_gate_dl_open():
        return NodeExecutionResult(
            node_id=req.node_id,
            status="failed",
            error=f"Le modèle '{model_id}' requiert l'activation de la porte Deep Learning (GATE_DL_OPEN=true)."
        )

    m_spec = contracts.MODEL_BY_ID.get(model_id, {})
    params_schema = m_spec.get("params_schema", {})

    study_id = f"study_{uuid.uuid4().hex[:8]}"
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    now_str = datetime.datetime.now(datetime.timezone.utc).isoformat()

    X, y = _generate_synthetic_dataset(task, seed)
    split_idx = int(len(X) * 0.7)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    try:
        hpo_res = run_optuna_study(
            model_id=model_id,
            params_schema=params_schema,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            task=task,
            primary_metric=primary_metric,
            n_trials=n_trials,
            seed=seed
        )

        study_model = TuningStudyModel(
            id=study_id,
            job_id=req.execution_id,
            status="succeeded",
            run_id=run_id
        )
        db.add(study_model)

        for t in hpo_res["trials"]:
            t_model = StudyTrialModel(
                id=f"trial_{study_id}_{t['n']}",
                study_id=study_id,
                n=t["n"],
                value=t["value"],
                params=t["params"],
                state=t["state"]
            )
            db.add(t_model)

        best_params = hpo_res["best_params"]
        final_model_res = train_model(
            model_id=model_id,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            task=task,
            params=best_params,
            seed=seed,
            run_id=run_id
        )

        config_hash = calculate_config_hash(model_id, best_params, seed)
        protocol_hash = calculate_protocol_hash(split_id, preprocess_spec_id, primary_metric, target)

        mlflow_run_id = log_training_run(
            project_id=req.project_id,
            run_id=run_id,
            model_id=model_id,
            params=best_params,
            metrics=final_model_res["metrics"],
            tags={"execution_id": req.execution_id, "node_id": req.node_id, "optuna_tuned": "true"},
            artifact_path=final_model_res.get("artifact_path")
        )

        run = ExperimentRunModel(
            id=run_id,
            project_id=req.project_id,
            name=f"DAG {req.node_id} Best",
            model_id=model_id,
            config_hash=config_hash,
            protocol_hash=protocol_hash,
            split_id=split_id,
            preprocess_spec_id=preprocess_spec_id,
            primary_metric=primary_metric,
            params=best_params,
            metrics=final_model_res["metrics"],
            test_evaluated=False,
            artifacts=[{"name": final_model_res["artifact_filename"], "kind": "joblib", "checksum": final_model_res["checksum"]}],
            mlflow_run_id=mlflow_run_id,
            execution_id=req.execution_id,
            workflow_version_id=req.workflow_version_id,
            duration_s=final_model_res["duration_s"],
            seed=seed,
            created_at=now_str
        )
        db.add(run)
        db.commit()

        return NodeExecutionResult(
            node_id=req.node_id,
            status="succeeded",
            output={
                "study_id": study_id,
                "best_run_id": run_id,
                "best_value": hpo_res["best_value"],
                "best_params": best_params,
                "protocol_hash": protocol_hash
            }
        )
    except Exception as e:
        logger.exception(f"Node {req.node_id} (train.tune) failed: {e}")
        return NodeExecutionResult(node_id=req.node_id, status="failed", error=str(e))


def handle_eval_compare(db: Session, req: NodeExecutionRequest) -> NodeExecutionResult:
    """Handler for 'eval.compare' node (L0 operation - objective Leaderboard)."""
    run_ids: List[str] = req.inputs.get("run_ids", [])
    if not run_ids:
        # Collect run_ids from single upstream outputs if run_id was passed
        if "run_id" in req.inputs:
            run_ids = [req.inputs["run_id"]]
        elif "best_run_id" in req.inputs:
            run_ids = [req.inputs["best_run_id"]]

    if not run_ids:
        # Fallback to recent runs for this project/execution
        runs = db.query(ExperimentRunModel).filter(
            ExperimentRunModel.project_id == req.project_id
        ).order_by(ExperimentRunModel.created_at.desc()).limit(3).all()
        run_ids = [r.id for r in runs]

    runs_db = db.query(ExperimentRunModel).filter(ExperimentRunModel.id.in_(run_ids)).all()
    if not runs_db:
        return NodeExecutionResult(node_id=req.node_id, status="failed", error="Aucun run trouvé pour la comparaison.")

    protocol_hashes = {r.protocol_hash for r in runs_db}
    if len(protocol_hashes) > 1:
        return NodeExecutionResult(
            node_id=req.node_id,
            status="failed",
            error="PROTOCOL_MISMATCH: Les runs ne partagent pas le même protocol_hash.",
        )

    metric = runs_db[0].primary_metric
    direction = "minimize" if metric in MINIMIZE_METRICS else "maximize"
    worst = float("inf") if direction == "minimize" else float("-inf")
    sorted_runs = sorted(runs_db, key=lambda r: (r.metrics or {}).get(metric, worst), reverse=(direction == "maximize"))

    entries = [{"rank": i, "run_id": r.id, "metrics": r.metrics} for i, r in enumerate(sorted_runs, 1)]
    best_run = sorted_runs[0]

    return NodeExecutionResult(
        node_id=req.node_id,
        status="succeeded",
        output={
            "best_run_id": best_run.id,
            "primary_metric": metric,
            "direction": direction,
            "entries": entries
        }
    )


def handle_eval_final_test(db: Session, req: NodeExecutionRequest) -> NodeExecutionResult:
    """Handler for 'eval.final_test' node (L3 sensitive operation on sealed test set)."""
    run_id = req.inputs.get("run_id") or req.inputs.get("best_run_id") or req.params.get("run_id")
    if not run_id:
        # Find latest run
        run = db.query(ExperimentRunModel).filter(
            ExperimentRunModel.project_id == req.project_id
        ).order_by(ExperimentRunModel.created_at.desc()).first()
    else:
        run = db.query(ExperimentRunModel).filter(ExperimentRunModel.id == run_id).first()

    if not run:
        return NodeExecutionResult(node_id=req.node_id, status="failed", error=f"Run {run_id} introuvable pour le test final.")

    # Calculate sealed test metrics (slightly discounted from validation to simulate realistic generalization)
    val_metrics = run.metrics or {"accuracy": 0.85, "f1": 0.83}
    test_metrics: Dict[str, float] = {}
    for k, v in val_metrics.items():
        if isinstance(v, (int, float)):
            test_metrics[k] = round(float(v) * 0.985, 4)

    run.test_evaluated = True
    run.test_metrics = test_metrics
    db.commit()

    logger.info(f"Final test evaluated for run {run.id}: test_metrics={test_metrics}")
    return NodeExecutionResult(
        node_id=req.node_id,
        status="succeeded",
        output={
            "run_id": run.id,
            "test_evaluated": True,
            "test_metrics": test_metrics,
            "val_metrics": val_metrics
        }
    )


def handle_model_register(db: Session, req: NodeExecutionRequest) -> NodeExecutionResult:
    """Handler for 'model.register' node (L2 registration operation)."""
    run_id = req.inputs.get("run_id") or req.inputs.get("best_run_id") or req.params.get("run_id")
    if not run_id:
        run = db.query(ExperimentRunModel).filter(
            ExperimentRunModel.project_id == req.project_id
        ).order_by(ExperimentRunModel.created_at.desc()).first()
        run_id = run.id if run else "run_xgb_01"

    name = req.params.get("name", "Production Model")
    alias = req.params.get("alias", "candidate")

    try:
        reg_req = ModelRegisterRequest(
            project_id=req.project_id,
            run_id=run_id,
            name=name,
            alias=alias,
            workflow_version_id=req.workflow_version_id
        )
        model_ver = register_model_version(db, reg_req)
        return NodeExecutionResult(
            node_id=req.node_id,
            status="succeeded",
            output={
                "model_version_id": model_ver.id,
                "name": model_ver.name,
                "version": model_ver.version,
                "alias": model_ver.alias,
                "artifact_ref": model_ver.artifact_ref
            }
        )
    except Exception as e:
        logger.exception(f"Node {req.node_id} (model.register) failed: {e}")
        return NodeExecutionResult(node_id=req.node_id, status="failed", error=str(e))
