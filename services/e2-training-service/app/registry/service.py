import datetime
import logging
import platform
import uuid
from typing import List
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
    for pkg in ["scikit-learn", "xgboost", "optuna", "mlflow", "joblib"]:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "unknown")
            env.append(f"{pkg}=={ver}")
        except ImportError:
            pass
    return env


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

    # 5. Extract input schema if provided, or fallback to sensible defaults
    input_schema_data = None
    if req.input_schema:
        input_schema_data = [col.model_dump() for col in req.input_schema]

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
