import os
import logging
from typing import Generator, Dict, Any
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import declarative_base, sessionmaker, Session

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./e2_dev.db")
if DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def check_db_health() -> Dict[str, Any]:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {
            "status": "connected",
            "dialect": engine.dialect.name
        }
    except Exception as e:
        logger.warning(f"Database health check failed: {e}")
        return {
            "status": "disconnected",
            "error": str(e)
        }

def seed_initial_data(session: Session):
    try:
        from .models import (
            ModelCatalogModel, TrainingJobModel, ExperimentRunModel,
            TuningStudyModel, StudyTrialModel, ModelRegistryModel
        )
        from .contracts import contracts
    except (ImportError, ValueError):
        from models import (
            ModelCatalogModel, TrainingJobModel, ExperimentRunModel,
            TuningStudyModel, StudyTrialModel, ModelRegistryModel
        )
        from contracts import contracts
    try:
        if session.query(ModelCatalogModel).count() == 0:
            logger.info("Seeding initial data into E2 database...")
            catalog_rows = [ModelCatalogModel(id=m["id"], family=m["family"], name=m["label"],
                                              description=f"{m['family']} — {', '.join(m['task'])}",
                                              default_params={k: p["default"] for k, p in m["params_schema"].get("properties", {}).items() if "default" in p})
                            for m in contracts.MODELS]
            session.add_all(catalog_rows)

        if session.query(TrainingJobModel).count() == 0:
            job = TrainingJobModel(
                id="job_train_01",
                project_id="p_churn",
                model_id="gradient_boosting",
                status="succeeded",
                progress=1.0,
                metrics={"accuracy": 0.879},
                run_id="run_xgb_01",
                created_at="2026-11-05T10:44:00Z"
            )
            session.add(job)

        if session.query(ExperimentRunModel).count() == 0:
            runs = [
                ExperimentRunModel(
                    id="run_rf_01",
                    project_id="p_churn",
                    name="Random Forest Baseline",
                    model_id="random_forest",
                    config_hash="sha256:cfg_rf_001",
                    protocol_hash="sha256:proto_churn_v1",
                    split_id="split_01",
                    preprocess_spec_id="prep_01",
                    primary_metric="accuracy",
                    params={"n_estimators": 100, "max_depth": 10},
                    metrics={"accuracy": 0.842, "f1": 0.821, "roc_auc": 0.887},
                    metrics_std={"accuracy": 0.012, "f1": 0.015},
                    test_metrics={"accuracy": 0.835, "f1": 0.815},
                    test_evaluated=True,
                    artifacts=[{"name": "model.pkl", "kind": "scikit-learn", "checksum": "sha256:art_rf_001"}],
                    curve=[{"epoch": 1, "train": 0.72, "validation": 0.70}, {"epoch": 2, "train": 0.85, "validation": 0.84}],
                    mlflow_run_id="mlflow_rf_001",
                    execution_id="exec_01",
                    workflow_version_id="wfv_01",
                    duration_s=14.2,
                    seed=42,
                    created_at="2026-11-05T10:30:00Z"
                ),
                ExperimentRunModel(
                    id="run_xgb_01",
                    project_id="p_churn",
                    name="XGBoost Fine-Tuned",
                    model_id="gradient_boosting",
                    config_hash="sha256:cfg_xgb_001",
                    protocol_hash="sha256:proto_churn_v1",
                    split_id="split_01",
                    preprocess_spec_id="prep_01",
                    primary_metric="accuracy",
                    params={"n_estimators": 150, "learning_rate": 0.05, "max_depth": 6},
                    metrics={"accuracy": 0.879, "f1": 0.865, "roc_auc": 0.923},
                    metrics_std={"accuracy": 0.009, "f1": 0.011},
                    test_metrics={"accuracy": 0.871, "f1": 0.858},
                    test_evaluated=True,
                    artifacts=[{"name": "xgboost.json", "kind": "xgboost", "checksum": "sha256:art_xgb_001"}],
                    curve=[{"epoch": 1, "train": 0.75, "validation": 0.73}, {"epoch": 5, "train": 0.89, "validation": 0.87}],
                    mlflow_run_id="mlflow_xgb_001",
                    execution_id="exec_01",
                    workflow_version_id="wfv_01",
                    duration_s=28.5,
                    seed=42,
                    created_at="2026-11-05T10:45:00Z"
                )
            ]
            session.add_all(runs)

        if session.query(TuningStudyModel).count() == 0:
            study = TuningStudyModel(
                id="study_01",
                job_id="job_train_01",
                status="succeeded",
                run_id="run_xgb_01"
            )
            trials = [
                StudyTrialModel(id="trial_01_1", study_id="study_01", n=1, value=0.82, state="COMPLETE"),
                StudyTrialModel(id="trial_01_2", study_id="study_01", n=2, value=0.85, state="COMPLETE"),
                StudyTrialModel(id="trial_01_3", study_id="study_01", n=3, value=0.879, state="COMPLETE"),
            ]
            session.add(study)
            session.add_all(trials)

        if session.query(ModelRegistryModel).count() == 0:
            mod = ModelRegistryModel(
                id="mv_xgb_prod",
                name="Customer Churn Predictor",
                version=1,
                run_id="run_xgb_01",
                project_id="p_churn",
                alias="production",
                artifact_ref="s3://models/p_churn/xgb_churn_v1.tar.gz",
                input_schema=[
                    {"name": "tenure_months", "dtype": "int", "nullable": False},
                    {"name": "monthly_charges", "dtype": "float", "nullable": True},
                    {"name": "contract_type", "dtype": "category", "nullable": False}
                ],
                environment=["python==3.12", "xgboost==2.0.0"],
                checksum="sha256:mod_prod_001",
                test_evaluated=True,
                workflow_version_id="wfv_01",
                created_at="2026-11-05T11:00:00Z"
            )
            session.add(mod)

        session.commit()
        logger.info("E2 initial data seeded successfully.")
    except Exception as e:
        session.rollback()
        logger.warning(f"Seeding failed in E2: {e}")

def ensure_database_exists() -> None:
    """Create the service database on PostgreSQL if it is missing.

    docker/postgres/init-db.sql only runs on a fresh volume, so a volume created
    before that script existed would otherwise leave the service without a database.
    """
    url = make_url(DATABASE_URL)
    if not url.drivername.startswith("postgresql") or not url.database:
        return
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT", pool_pre_ping=True)
    try:
        with admin.connect() as conn:
            exists = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": url.database}).scalar()
            if not exists:
                logger.info(f"Creating missing database {url.database}")
                conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    finally:
        admin.dispose()


def _backfill(col):
    if col.nullable:
        return None
    if col.default is not None and col.default.is_scalar:
        return col.default.arg
    return {"VARCHAR": "", "STRING": "", "TEXT": "", "INTEGER": 0, "FLOAT": 0.0, "BOOLEAN": False}.get(
        type(col.type).__name__.upper())


def repair_schema() -> None:
    """create_all never alters an existing table, so a database created by an older E2 keeps its old columns and every
    insert fails ("column model_id does not exist"). Adds the missing columns (nullable, existing rows stay valid) and,
    on PostgreSQL, drops NOT NULL on old columns the models no longer write. Never drops a table, column or row.
    shortcut: not real migrations; move to Alembic once a change needs to transform data."""
    insp = inspect(engine)
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if not insp.has_table(table.name):
                continue
            existing = {c["name"]: c for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name not in existing:
                    logger.warning(f"Schema repair: adding column {table.name}.{col.name}")
                    conn.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {col.type.compile(dialect=engine.dialect)}'))
                    fill = _backfill(col)
                    if fill is not None:  # old rows get a value so reads that expect a non-null field keep working
                        conn.execute(text(f'UPDATE "{table.name}" SET "{col.name}" = :v'), {"v": fill})
            if engine.dialect.name != "postgresql":
                continue  # SQLite cannot drop NOT NULL; dev databases there are disposable
            for name, info in existing.items():
                if name not in table.columns and not info["nullable"]:
                    logger.warning(f"Schema repair: {table.name}.{name} is no longer written, dropping its NOT NULL")
                    conn.execute(text(f'ALTER TABLE "{table.name}" ALTER COLUMN "{name}" DROP NOT NULL'))


def init_db():
    """Prepare the database. Raises on failure so the container restarts instead of serving 500s."""
    try:
        ensure_database_exists()
        try:
            from . import models  # noqa: F401  (register tables on Base.metadata)
        except (ImportError, ValueError):
            import models  # noqa: F401
        Base.metadata.create_all(bind=engine)
        repair_schema()
        with SessionLocal() as session:
            seed_initial_data(session)
        logger.info("Database ready.")
    except Exception:
        logger.exception("Database initialization failed")
        raise
