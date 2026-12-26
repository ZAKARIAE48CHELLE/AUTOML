import datetime
import logging
import os
from pathlib import Path
import platform
from importlib.metadata import PackageNotFoundError, version
import uuid
from typing import Any, Dict, List, Optional
import joblib
from sqlalchemy import func
from sqlalchemy.orm import Session

try:
    from app.models import ExperimentRunModel, ModelRegistryModel
    from app.schemas import ModelRegisterRequest
except (ImportError, ValueError):
    from models import ExperimentRunModel, ModelRegistryModel
    from schemas import ModelRegisterRequest

logger = logging.getLogger(__name__)


def get_current_environment() -> List[str]:
    """Captures the runtime environment packages for reproducibility."""
    env = [f"python=={platform.python_version()}"]
    for pkg in ["scikit-learn", "xgboost", "lightgbm", "catboost", "optuna", "mlflow", "joblib"]:
        try:  # by package name: scikit-learn is imported as sklearn, so importing it by this name never found it
            env.append(f"{pkg}=={version(pkg)}")
        except PackageNotFoundError:
            pass
    return env


def _infer_input_schema_from_run(run: ExperimentRunModel, artifact_ref: str) -> Optional[List[Dict[str, Any]]]:
    """Infers input_schema from run metadata or serialized artifact when not explicitly provided."""
    # 1. Check if run params carry explicit feature column metadata
    if isinstance(run.params, dict) and isinstance(run.params.get("input_schema"), list):
        return run.params["input_schema"]

    # 2. Locate artifact on disk to inspect fitted feature names / dimensions
    clean_name = artifact_ref.split("/")[-1].split("\\")[-1]
    candidate_dirs = [
        Path(os.getenv("ARTIFACTS_DIR", Path(__file__).resolve().parents[2] / "artifacts")),
        Path(__file__).resolve().parents[1] / "engine" / "artifacts",
        Path(__file__).resolve().parents[2] / "artifacts",
        Path.cwd() / "artifacts",
    ]
    artifact_path: Optional[Path] = None
    for d in candidate_dirs:
        for p in (d / run.id / clean_name, d / clean_name):
            if p.is_file():
                artifact_path = p
                break
        if artifact_path is not None:
            break

    if artifact_path is None or artifact_path.suffix != ".joblib":
        return None

    try:
        loaded = joblib.load(artifact_path)
    except Exception as exc:
        logger.debug(f"Could not inspect artifact {artifact_path} for input_schema: {exc}")
        return None

    if isinstance(loaded, dict):
        if isinstance(loaded.get("input_schema"), list):
            return loaded["input_schema"]
        loaded = loaded.get("pipeline") or loaded.get("estimator") or loaded

    raw_schema = getattr(loaded, "_aistudio_input_schema", None)
    if isinstance(raw_schema, list) and raw_schema:
        return raw_schema

    feature_names = getattr(loaded, "feature_names_in_", None)
    if feature_names is not None:
        dtypes_map: Dict[str, str] = {}
        # Try extracting column dtypes from a ColumnTransformer if present
        named_steps = getattr(loaded, "named_steps", None)
        if isinstance(named_steps, dict):
            for step in named_steps.values():
                transformers = getattr(step, "transformers_", None)
                if transformers:
                    for name, trans, cols in transformers:
                        if isinstance(cols, (list, tuple)):
                            t_str = str(trans).lower() + " " + str(name).lower()
                            inferred_dtype = "category" if any(k in t_str for k in ("cat", "onehot", "ordinal")) else "float"
                            for c in cols:
                                dtypes_map[str(c)] = inferred_dtype
        return [
            {"name": str(col), "dtype": dtypes_map.get(str(col), "float"), "nullable": True}
            for col in feature_names
        ]

    n_features = getattr(loaded, "n_features_in_", None) or getattr(loaded, "input_dim_", None)
    if isinstance(n_features, int) and n_features > 0:
        return [
            {"name": f"f{i}", "dtype": "float", "nullable": False}
            for i in range(n_features)
        ]

    return None


def register_model_version(db: Session, req: ModelRegisterRequest) -> ModelRegistryModel:
    """
    Registers a new immutable model version from an executed and validated experiment run.
    """
    # 1. Verify the parent experiment run exists
    run = db.query(ExperimentRunModel).filter(ExperimentRunModel.id == req.run_id).first()
    if not run:
        raise ValueError(f"Run introuvable : {req.run_id}")

    # 2. Determine sequential version number for this model name & project
    max_ver = db.query(func.max(ModelRegistryModel.version)).filter(
        ModelRegistryModel.project_id == req.project_id,
        ModelRegistryModel.name == req.name
    ).scalar()
    next_version = (max_ver or 0) + 1

    # 3. Retrieve artifact reference and checksum from the run
    artifact_ref = f"artifacts://{req.project_id}/{run.id}/model.joblib"
    checksum = f"sha256:{uuid.uuid4().hex}"
    if run.artifacts and len(run.artifacts) > 0:
        art = run.artifacts[0]
        artifact_ref = f"artifacts://{req.project_id}/{run.id}/{art.get('name', 'model.joblib')}"
        checksum = art.get("checksum", checksum)

    # 4. Generate clean model version identifier
    clean_name = req.name.lower().replace(" ", "_").replace("-", "_")[:20]
    model_version_id = f"mv_{clean_name}_v{next_version}_{uuid.uuid4().hex[:6]}"

    # 5. Extract input schema if provided, or infer automatically from run/artifact
    input_schema_data = None
    if req.input_schema:
        input_schema_data = [col.model_dump() for col in req.input_schema]
    else:
        input_schema_data = _infer_input_schema_from_run(run, artifact_ref)

    now_str = datetime.datetime.now(datetime.timezone.utc).isoformat()

    # 6. Demote existing alias if promoting to production
    if req.alias == "production":
        existing_prods = db.query(ModelRegistryModel).filter(
            ModelRegistryModel.project_id == req.project_id,
            ModelRegistryModel.name == req.name,
            ModelRegistryModel.alias == "production"
        ).all()
        for p in existing_prods:
            p.alias = "staging"

    model_ver = ModelRegistryModel(
        id=model_version_id,
        project_id=req.project_id,
        name=req.name,
        version=next_version,
        run_id=req.run_id,
        alias=req.alias,
        artifact_ref=artifact_ref,
        input_schema=input_schema_data,
        environment=get_current_environment(),
        checksum=checksum,
        test_evaluated=run.test_evaluated,
        workflow_version_id=req.workflow_version_id or run.workflow_version_id,
        created_at=now_str
    )
    db.add(model_ver)
    db.commit()
    db.refresh(model_ver)
    logger.info(f"Registered new model version: {model_ver.id} ({req.name} v{next_version}, alias={req.alias})")
    return model_ver


def update_model_alias(db: Session, model_id: str, new_alias: str) -> ModelRegistryModel:
    """Updates the deployment alias (candidate, staging, production) of a registered model."""
    m = db.query(ModelRegistryModel).filter(ModelRegistryModel.id == model_id).first()
    if not m:
        raise ValueError(f"Modèle introuvable dans le registre : {model_id}")

    # Demote old production if setting this one to production
    if new_alias == "production":
        existing_prods = db.query(ModelRegistryModel).filter(
            ModelRegistryModel.project_id == m.project_id,
            ModelRegistryModel.name == m.name,
            ModelRegistryModel.alias == "production",
            ModelRegistryModel.id != model_id
        ).all()
        for p in existing_prods:
            p.alias = "staging"

    m.alias = new_alias
    db.commit()
    db.refresh(m)
    logger.info(f"Updated alias for model {m.id} to {new_alias}")
    return m
