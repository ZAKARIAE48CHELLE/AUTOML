from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

try:
    from .contracts import contracts
except (ImportError, ValueError):
    from contracts import contracts

# Types de pipeline et modalités : catalogue partagé (packages/contracts).
Task = Literal[tuple(contracts.TASKS)]  # type: ignore[valid-type]
Modality = Literal[tuple(contracts.MODALITIES)]  # type: ignore[valid-type]
JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]

class ModelSpec(BaseModel):
    id: str
    version: str
    family: str
    label: str
    task: List[Task]
    modality: Modality = "tabular"
    params_schema: Dict[str, Any]
    dependencies: List[str]
    determinism: Literal["exact", "tolerance"]
    deep_learning: Optional[bool] = False
    disabled: Optional[bool] = False

class TrainingResources(BaseModel):
    cpu: int
    gpu: int
    max_minutes: int
    concurrency: int
    budget_caps: Dict[str, int]

class TrainingValidateRequest(BaseModel):
    split_id: str
    preprocess_spec_id: str
    model_id: str
    params: Dict[str, Any]
    primary_metric: str
    budget: Optional[Dict[str, int]] = None
    task: Optional[Task] = None

class TrainModelRequest(BaseModel):
    project_id: str = "p_churn"
    split_id: str = "split_01"
    preprocess_spec_id: str = "prep_01"
    model_id: str = "random_forest"
    params: Dict[str, Any] = {}
    primary_metric: str = "accuracy"
    task: Optional[Task] = "classification"
    seed: int = 42
    target: Optional[str] = "churn"
    execution_ref: Optional[Dict[str, Any]] = None
    execution_id: Optional[str] = None
    workflow_version_id: Optional[str] = None

class TuneModelRequest(BaseModel):
    project_id: str = "p_churn"
    split_id: str = "split_01"
    preprocess_spec_id: str = "prep_01"
    model_id: str = "random_forest"
    primary_metric: str = "accuracy"
    task: Optional[Task] = "classification"
    n_trials: int = 10
    max_minutes: int = 2
    seed: int = 42
    target: Optional[str] = "churn"
    execution_ref: Optional[Dict[str, Any]] = None
    execution_id: Optional[str] = None
    workflow_version_id: Optional[str] = None

class ValidationIssue(BaseModel):
    code: str
    severity: Literal["error", "warning", "info"]
    node_id: Optional[str] = None
    path: Optional[str] = None
    message: str
    hint: Optional[str] = None

class ValidationLayer(BaseModel):
    layer: Literal["structure", "data", "training", "policy"]
    status: Literal["ok", "warning", "error"]
    issues: List[ValidationIssue]

class ValidationReport(BaseModel):
    subject: Dict[str, Any]
    content_hash: str
    status: Literal["ok", "warning", "error"]
    layers: List[ValidationLayer]
    catalog_version: str = "1.0.0"
    created_at: Optional[str] = None

class TrainingJob(BaseModel):
    id: str
    status: JobStatus
    progress: float
    metrics: Optional[Dict[str, float]] = None
    logs_ref: Optional[str] = None
    run_id: Optional[str] = None
    error_code: Optional[str] = None
    message: Optional[str] = None
    model_id: str
    created_at: str

class StudyTrial(BaseModel):
    n: int
    value: float

class Study(BaseModel):
    id: str
    job_id: str
    status: JobStatus
    run_id: Optional[str] = None
    trials: List[StudyTrial]
    best_trial: Optional[StudyTrial] = None
    job: TrainingJob

class ArtifactRef(BaseModel):
    name: str
    kind: str
    checksum: str

class LearningCurvePoint(BaseModel):
    epoch: int
    train: float
    validation: float

class ExperimentRun(BaseModel):
    id: str
    project_id: str
    name: str
    model_id: str
    config_hash: str
    protocol_hash: str
    split_id: str
    preprocess_spec_id: str
    primary_metric: str
    params: Dict[str, Any]
    metrics: Dict[str, float]
    metrics_std: Optional[Dict[str, float]] = None  # spread of cv_metrics over the folds
    cv_metrics: Optional[Dict[str, float]] = None  # mean over the folds; metrics = the validation rows
    test_metrics: Optional[Dict[str, float]] = None
    test_evaluated: bool = False
    artifacts: List[ArtifactRef] = []
    curve: Optional[List[LearningCurvePoint]] = None
    confusion_matrix: Optional[List[List[int]]] = None
    class_labels: Optional[List[str]] = None  # label of each line/column of confusion_matrix
    mlflow_run_id: str
    execution_id: Optional[str] = None
    workflow_version_id: Optional[str] = None
    created_at: str
    duration_s: float
    seed: int = 42

class CompareRequest(BaseModel):
    run_ids: List[str]

class LeaderboardEntry(BaseModel):
    run_id: str
    rank: int
    metrics: Dict[str, float]

class Leaderboard(BaseModel):
    protocol_hash: str
    primary_metric: str
    direction: Literal["maximize", "minimize"]
    entries: List[LeaderboardEntry]

class DatasetColumn(BaseModel):
    name: str
    dtype: str
    nullable: bool = False

class ModelVersion(BaseModel):
    id: str
    name: str
    version: int
    run_id: str
    alias: Optional[Literal["candidate", "staging", "production"]] = None
    artifact_ref: str
    created_at: str
    input_schema: Optional[List[DatasetColumn]] = None
    environment: Optional[List[str]] = None
    checksum: Optional[str] = None
    test_evaluated: bool = False
    workflow_version_id: Optional[str] = None
    decision_threshold: Optional[float] = None

class ModelDetail(ModelVersion):
    run: ExperimentRun

class ModelRegisterRequest(BaseModel):
    project_id: str
    run_id: str
    name: str
    alias: Optional[Literal["candidate", "staging", "production"]] = "candidate"
    workflow_version_id: Optional[str] = None
    input_schema: Optional[List[DatasetColumn]] = None

class ModelAliasUpdateRequest(BaseModel):
    alias: Literal["candidate", "staging", "production"]

class ModelThresholdUpdateRequest(BaseModel):
    """Probability from which the positive class is predicted; null restores the default (50 %)."""
    decision_threshold: Optional[float] = Field(default=None, ge=0.01, le=0.99)

class RunUpdateRequest(BaseModel):
    name: str

class PredictRequest(BaseModel):
    model_version_id: str
    records: Optional[List[Dict[str, Any]]] = None
    inputs: Optional[List[Dict[str, Any]]] = None
    dataset_version_id: Optional[str] = None

class PredictResult(BaseModel):
    predictions: List[Any]
    probabilities: Optional[List[List[float]]] = None
    classes: Optional[List[str]] = None
    schema_warnings: List[str] = []

class NodeExecutionRequest(BaseModel):
    execution_id: str
    node_id: str
    project_id: str
    workflow_version_id: Optional[str] = None
    params: Dict[str, Any] = {}
    inputs: Dict[str, Any] = {}

class NodeExecutionResult(BaseModel):
    node_id: str
    status: Literal["succeeded", "failed"] = "succeeded"
    output: Dict[str, Any] = {}
    error: Optional[str] = None

