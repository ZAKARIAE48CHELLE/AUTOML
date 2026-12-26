import datetime
from sqlalchemy import Column, String, Integer, DateTime, Text, JSON, Float, Boolean
try:
    from .database import Base
except (ImportError, ValueError):
    from database import Base


def _utcnow() -> datetime.datetime:
    """Naive UTC timestamp."""
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


class ModelCatalogModel(Base):
    __tablename__ = "model_catalog"

    id = Column(String(64), primary_key=True, index=True)
    family = Column(String(64), index=True, nullable=False)
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    default_params = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=_utcnow)


class TrainingJobModel(Base):
    __tablename__ = "training_jobs"

    id = Column(String(64), primary_key=True, index=True)
    project_id = Column(String(64), index=True, nullable=False)
    model_id = Column(String(64), nullable=False)
    status = Column(String(32), default="queued", nullable=False)
    progress = Column(Float, default=0.0, nullable=False)
    metrics = Column(JSON, nullable=True)
    logs_ref = Column(String(255), nullable=True)
    run_id = Column(String(64), nullable=True)
    study_id = Column(String(64), nullable=True)
    error_code = Column(String(64), nullable=True)
    message = Column(Text, nullable=True)
    created_at = Column(String(64), nullable=False)
    completed_at = Column(DateTime, nullable=True)


class ExperimentRunModel(Base):
    __tablename__ = "experiment_runs"

    id = Column(String(64), primary_key=True, index=True)
    project_id = Column(String(64), index=True, nullable=False)
    name = Column(String(255), nullable=False)
    model_id = Column(String(64), index=True, nullable=False)
    config_hash = Column(String(128), nullable=False)
    protocol_hash = Column(String(128), index=True, nullable=False)
    split_id = Column(String(64), nullable=False)
    preprocess_spec_id = Column(String(64), nullable=False)
    primary_metric = Column(String(64), nullable=False)
    params = Column(JSON, nullable=False)
    metrics = Column(JSON, nullable=False)
    metrics_std = Column(JSON, nullable=True)  # spread of cv_metrics over the folds, not of metrics (validation rows)
    cv_metrics = Column(JSON, nullable=True)
    test_metrics = Column(JSON, nullable=True)
    test_evaluated = Column(Boolean, default=False, nullable=False)
    artifacts = Column(JSON, default=list, nullable=False)
    curve = Column(JSON, nullable=True)
    confusion_matrix = Column(JSON, nullable=True)
    class_labels = Column(JSON, nullable=True)  # label of each line/column of confusion_matrix
    mlflow_run_id = Column(String(64), nullable=True)
    execution_id = Column(String(64), index=True, nullable=True)
    workflow_version_id = Column(String(64), index=True, nullable=True)
    duration_s = Column(Float, default=0.0, nullable=False)
    seed = Column(Integer, default=42, nullable=False)
    created_at = Column(String(64), nullable=False)


class TuningStudyModel(Base):
    __tablename__ = "tuning_studies"

    id = Column(String(64), primary_key=True, index=True)
    job_id = Column(String(64), index=True, nullable=False)
    status = Column(String(32), default="queued", nullable=False)
    run_id = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=_utcnow)


class StudyTrialModel(Base):
    __tablename__ = "study_trials"

    id = Column(String(64), primary_key=True, index=True)
    study_id = Column(String(64), index=True, nullable=False)
    n = Column(Integer, nullable=False)
    value = Column(Float, nullable=False)
    params = Column(JSON, nullable=True)
    state = Column(String(32), default="COMPLETE", nullable=False)


class ModelRegistryModel(Base):
    __tablename__ = "model_registry"

    id = Column(String(64), primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    version = Column(Integer, default=1, nullable=False)
    run_id = Column(String(64), index=True, nullable=False)
    project_id = Column(String(64), index=True, nullable=True)
    alias = Column(String(32), default="candidate", nullable=True)
    artifact_ref = Column(String(255), nullable=False)
    input_schema = Column(JSON, nullable=True)
    environment = Column(JSON, nullable=True)
    checksum = Column(String(128), nullable=True)
    test_evaluated = Column(Boolean, default=False, nullable=False)
    workflow_version_id = Column(String(64), index=True, nullable=True)
    decision_threshold = Column(Float, nullable=True)  # binary classifiers only; null = the model's own rule (50 %)
    created_at = Column(String(64), nullable=False)


class IdempotencyKeyModel(Base):
    """Response of a POST already served for an Idempotency-Key, replayed when the caller (E4) retries."""
    __tablename__ = "idempotency_keys"

    key = Column(String(200), primary_key=True)
    kind = Column(String(32), nullable=False)
    response = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=_utcnow)
