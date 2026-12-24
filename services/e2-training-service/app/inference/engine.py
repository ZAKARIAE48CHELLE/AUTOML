import importlib
import json
import logging
import os
import zlib
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import is_outlier_detector, is_regressor
from sqlalchemy.orm import Session

try:
    from app.models import ModelRegistryModel
    from app.schemas import PredictRequest, PredictResult
except (ImportError, ValueError):
    from models import ModelRegistryModel
    from schemas import PredictRequest, PredictResult

logger = logging.getLogger(__name__)

# In-memory LRU model cache: {model_version_id: loaded_estimator}
_MODEL_CACHE: dict[str, Any] = {}
_MAX_CACHE_SIZE = 16


def _get_artifact_dirs() -> list[Path]:
    dirs = []
    env_dir = os.getenv("ARTIFACTS_DIR")
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.extend([
        Path(__file__).resolve().parents[1] / "engine" / "artifacts",
        Path(__file__).resolve().parents[2] / "artifacts",
        Path.cwd() / "artifacts",
    ])
    return dirs


class _TorchScriptAdapter:
    """Wraps a TorchScript module with a scikit-learn compatible predict/predict_proba interface."""

    def __init__(self, module: Any, classes: list[str] | None = None, is_classification: bool = True):
        self.module = module
        self.module.eval()
        self.classes_ = np.array(classes) if classes is not None else None
        self.is_classification = is_classification

    def _forward(self, X: Any) -> np.ndarray:
        import torch
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        with torch.no_grad():
            out = self.module(torch.from_numpy(arr)).cpu().numpy()
        return out

    def predict_proba(self, X: Any) -> np.ndarray:
        logits = self._forward(X)
        if logits.ndim == 1 or logits.shape[1] == 1:
            probs_pos = 1.0 / (1.0 + np.exp(-logits.reshape(-1, 1)))
            return np.hstack([1.0 - probs_pos, probs_pos])
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_l / np.sum(exp_l, axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        out = self._forward(X)
        if not self.is_classification or (out.ndim == 2 and out.shape[1] == 1 and self.classes_ is None):
            return out.reshape(-1)
        idx = np.argmax(out, axis=1)
        if self.classes_ is not None and len(self.classes_) > int(np.max(idx)):
            return self.classes_[idx]
        return idx


class _OnnxAdapter:
    """Wraps an onnxruntime.InferenceSession with a scikit-learn compatible predict/predict_proba interface."""

    def __init__(self, session: Any, classes: list[str] | None = None, is_classification: bool = True):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.classes_ = np.array(classes) if classes is not None else None
        self.is_classification = is_classification

    def _forward(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(self.session.run(None, {self.input_name: arr})[0])

    def predict_proba(self, X: Any) -> np.ndarray:
        logits = self._forward(X)
        if logits.ndim == 1 or logits.shape[1] == 1:
            probs_pos = 1.0 / (1.0 + np.exp(-logits.reshape(-1, 1)))
            return np.hstack([1.0 - probs_pos, probs_pos])
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_l / np.sum(exp_l, axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        out = self._forward(X)
        if not self.is_classification or (out.ndim == 2 and out.shape[1] == 1 and self.classes_ is None):
            return out.reshape(-1)
        idx = np.argmax(out, axis=1)
        if self.classes_ is not None and len(self.classes_) > int(np.max(idx)):
            return self.classes_[idx]
        return idx


class _BundleAdapter:
    """Applies a fitted preprocessor before invoking the underlying estimator."""

    def __init__(self, preprocessor: Any, estimator: Any):
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.classes_ = getattr(estimator, "classes_", None)
        self.feature_names_in_ = getattr(preprocessor, "feature_names_in_", None)

    def predict(self, X: Any) -> np.ndarray:
        X_t = self.preprocessor.transform(X)
        return self.estimator.predict(X_t)

    def predict_proba(self, X: Any) -> np.ndarray:
        X_t = self.preprocessor.transform(X)
        return self.estimator.predict_proba(X_t)


def _find_artifact_file(filename_or_ref: str, run_id: str | None = None) -> Path | None:
    """Finds a serialized model artifact file on the local filesystem."""
    clean_name = filename_or_ref.split("/")[-1].split("\\")[-1]

    for d in _get_artifact_dirs():
        if run_id:
            candidate = d / run_id / clean_name
            if candidate.is_file():
                return candidate
        candidate = d / clean_name
        if candidate.is_file():
            return candidate

    direct = Path(filename_or_ref)
    if direct.is_file():
        return direct

    return None


def _load_artifact(artifact_path: Path) -> Any:
    """Loads a .joblib, .pt (TorchScript), or .onnx artifact."""
    suffix = artifact_path.suffix.lower()

    if suffix == ".joblib":
        loaded = joblib.load(artifact_path)
        if isinstance(loaded, dict) and "estimator" in loaded:
            preproc = loaded.get("preprocessor")
            est = loaded["estimator"]
            return _BundleAdapter(preproc, est) if preproc is not None else est
        return loaded

    if suffix == ".pt":
        import torch
        module = torch.jit.load(str(artifact_path), map_location="cpu")
        return _TorchScriptAdapter(module)

    if suffix == ".onnx":
        # Check whether export_model_to_onnx wrote a TorchScript manifest fallback
        raw_head = artifact_path.read_bytes()[:64].lstrip()
        if raw_head.startswith(b"{"):
            manifest = json.loads(artifact_path.read_text(encoding="utf-8"))
            ts_name = manifest.get("torchscript_binary")
            if ts_name:
                ts_path = artifact_path.parent / ts_name
                if ts_path.is_file():
                    import torch
                    module = torch.jit.load(str(ts_path), map_location="cpu")
                    return _TorchScriptAdapter(module)
        try:
            ort = importlib.import_module("onnxruntime")
        except ImportError as exc:
            raise ValueError("Le package optionnel 'onnxruntime' est requis pour charger un fichier .onnx.") from exc
        session = ort.InferenceSession(str(artifact_path), providers=["CPUExecutionProvider"])
        return _OnnxAdapter(session)

    return joblib.load(artifact_path)


def _deterministic_str_encode(val: str) -> float:
    """Deterministic cross-process string encoding (never uses Python's randomized hash())."""
    return float(zlib.crc32(val.encode("utf-8")) % 1000) / 100.0


def _collect_unseen_category_warnings(
    df: pd.DataFrame,
    estimator: Any,
    warnings: list[str],
) -> None:
    """Inspects fitted OneHotEncoder/OrdinalEncoder steps to report unseen categories."""
    pipeline = getattr(estimator, "preprocessor", estimator)
    named_steps = getattr(pipeline, "named_steps", None)
    if not isinstance(named_steps, dict):
        return

    for step in named_steps.values():
        transformers = getattr(step, "transformers_", None)
        if not transformers:
            continue
        for _, trans, cols in transformers:
            categories = getattr(trans, "categories_", None)
            if categories is None and hasattr(trans, "named_steps"):
                for sub in trans.named_steps.values():
                    if hasattr(sub, "categories_"):
                        categories = sub.categories_
                        break
            if categories is None or not isinstance(cols, (list, tuple)):
                continue
            for col_name, known_cats in zip(cols, categories):
                if col_name not in df.columns:
                    continue
                known_set = {str(c) for c in known_cats}
                unseen = sorted({
                    str(v) for v in df[col_name].dropna().tolist()
                    if str(v) not in known_set
                })
                if unseen:
                    warnings.append(
                        f"Catégorie(s) inconnue(s) pour '{col_name}': {', '.join(unseen[:5])}."
                    )


def get_model_from_registry(db: Session, model_version_id: str) -> tuple[Any, ModelRegistryModel | None]:
    """Retrieves and caches the trained model estimator from the registry."""
    if model_version_id in _MODEL_CACHE:
        m = db.query(ModelRegistryModel).filter(ModelRegistryModel.id == model_version_id).first()
        return _MODEL_CACHE[model_version_id], m

    m = db.query(ModelRegistryModel).filter(ModelRegistryModel.id == model_version_id).first()
    if not m:
        return None, None

    artifact_path = _find_artifact_file(m.artifact_ref, m.run_id)
    estimator = None

    if artifact_path and artifact_path.is_file():
        estimator = _load_artifact(artifact_path)
        logger.info(f"Loaded estimator from {artifact_path} for {model_version_id}")
    elif m.id == "mv_xgb_prod" or str(m.artifact_ref).startswith("s3://"):
        # Seeded demo model (no local file on disk)
        logger.info(f"Using seeded demo estimator for {model_version_id}")
        from sklearn.ensemble import RandomForestClassifier
        X_dummy = np.array([[6, 80.0, 0], [12, 60.0, 1], [24, 50.0, 1], [36, 40.0, 2], [2, 95.0, 0]])
        y_dummy = np.array(["Yes", "No", "No", "No", "Yes"])
        estimator = RandomForestClassifier(n_estimators=10, random_state=42)
        estimator.fit(X_dummy, y_dummy)
    else:
        raise ValueError(
            f"Artefact introuvable pour le modèle '{model_version_id}' ({m.artifact_ref})."
        )

    if len(_MODEL_CACHE) >= _MAX_CACHE_SIZE:
        oldest_key = next(iter(_MODEL_CACHE))
        del _MODEL_CACHE[oldest_key]
    _MODEL_CACHE[model_version_id] = estimator

    return estimator, m


def validate_and_prepare_features(
    records: list[dict[str, Any]],
    input_schema: list[dict[str, Any]] | None,
    estimator: Any = None,
) -> tuple[Any, list[str]]:
    """
    Validates input records against input_schema and aligns them into either a
    schema-ordered DataFrame (for pipelines) or a deterministic float64 array.
    """
    warnings: list[str] = []

    if not records:
        return np.empty((0, 0)), warnings

    # Determine expected columns in exact training order
    expected_cols: list[str]
    schema_known = False
    if input_schema:
        expected_cols = [col["name"] for col in input_schema]
        schema_known = True
    elif estimator is not None and getattr(estimator, "feature_names_in_", None) is not None:
        expected_cols = [str(c) for c in estimator.feature_names_in_]
        schema_known = True
    else:
        expected_cols = list(records[0].keys())

    # Validate missing / non-nullable columns
    if input_schema:
        for col_spec in input_schema:
            col_name = col_spec["name"]
            is_nullable = col_spec.get("nullable", False)
            missing_count = sum(
                1 for r in records
                if col_name not in r or (r[col_name] is None and not is_nullable)
            )
            if missing_count > 0:
                warnings.append(
                    f"Colonne '{col_name}' manquante ou nulle dans {missing_count} enregistrement(s)."
                )

    # Warn on unexpected extra columns
    if schema_known:
        expected_set = set(expected_cols)
        extra_cols = sorted({k for r in records for k in r if k not in expected_set})
        if extra_cols:
            warnings.append(
                f"Colonne(s) supplémentaire(s) ignorée(s) : {', '.join(extra_cols)}."
            )

    # Build schema-aligned DataFrame (no truncation, no sorted-key scrambling)
    aligned_rows = [{col: r.get(col, None) for col in expected_cols} for r in records]
    df = pd.DataFrame(aligned_rows, columns=expected_cols)
    if input_schema:
        _bool_map = {True: 1.0, False: 0.0, "true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "yes": 1.0, "no": 0.0}
        _dtypes = {c["name"]: c.get("dtype") for c in input_schema}
        for col in expected_cols:
            dt = _dtypes.get(col)
            if dt == "bool":
                df[col] = df[col].map(lambda v: _bool_map.get(v.lower() if isinstance(v, str) else v, np.nan))
            elif dt in ("int", "float"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            elif dt == "text":
                df[col] = df[col].astype(object).where(df[col].notna(), np.nan)  # the imputer only knows NaN, not None

    # If estimator is a Pipeline / ColumnTransformer / Bundle, pass DataFrame directly
    accepts_dataframe = (
        isinstance(estimator, _BundleAdapter)
        or hasattr(estimator, "named_steps")
        or getattr(estimator, "feature_names_in_", None) is not None
    )
    if accepts_dataframe:
        _collect_unseen_category_warnings(df, estimator, warnings)
        return df, warnings

    # Raw numeric estimator fallback: deterministic conversion without hash() or truncation
    matrix: list[list[float]] = []
    for r in aligned_rows:
        row: list[float] = []
        for col in expected_cols:
            val = r.get(col)
            if isinstance(val, bool):
                row.append(1.0 if val else 0.0)
            elif isinstance(val, (int, float)) and val is not None:
                row.append(float(val))
            elif isinstance(val, str):
                row.append(_deterministic_str_encode(val))
            else:
                row.append(0.0)
        matrix.append(row)

    return np.array(matrix, dtype=np.float64), warnings


def is_binary_classifier(estimator: Any) -> bool:
    """A decision threshold only makes sense with two classes and probabilities."""
    classes = getattr(estimator, "classes_", None)
    return classes is not None and len(classes) == 2 and hasattr(estimator, "predict_proba")


def run_inference(db: Session, req: PredictRequest) -> PredictResult:
    """Executes real inference using the registered model version."""
    records = req.records or req.inputs or []

    if not records:
        return PredictResult(
            predictions=[],
            probabilities=None,
            classes=None,
            schema_warnings=["Aucun enregistrement fourni."]
        )

    estimator, model_meta = get_model_from_registry(db, req.model_version_id)
    if estimator is None or model_meta is None:
        raise ValueError(f"Modèle introuvable dans le registre : {req.model_version_id}")

    input_schema = model_meta.input_schema
    X, warnings = validate_and_prepare_features(records, input_schema, estimator=estimator)

    if model_meta.decision_threshold is not None and is_binary_classifier(estimator):
        above = estimator.predict_proba(X)[:, 1] >= model_meta.decision_threshold
        preds_raw = np.asarray(estimator.classes_)[above.astype(int)]
    else:
        preds_raw = estimator.predict(X)
    label_names: list[str] | None = getattr(estimator, "_aistudio_classes", None)
    if is_regressor(estimator) or is_outlier_detector(estimator):
        label_names = None  # models saved before the fix carry the target's values as class names
    predictions: list[Any] = []
    for p in preds_raw:
        val = p.item() if isinstance(p, np.generic) else p
        if label_names and isinstance(val, (int, np.integer)) and 0 <= int(val) < len(label_names):
            predictions.append(label_names[int(val)])
        else:
            predictions.append(str(val) if not isinstance(val, (int, float)) else val)

    classes: list[str] | None = None
    if label_names:
        classes = [str(c) for c in label_names]
    elif getattr(estimator, "classes_", None) is not None:
        classes = [str(c) for c in estimator.classes_]

    probabilities: list[list[float]] | None = None
    if hasattr(estimator, "predict_proba"):
        try:
            probs_raw = estimator.predict_proba(X)
            probabilities = [[round(float(p), 4) for p in row] for row in probs_raw]
        except (ValueError, TypeError, AttributeError, RuntimeError) as exc:
            logger.debug(f"predict_proba unavailable for {req.model_version_id}: {exc}")
            probabilities = None

    return PredictResult(
        predictions=predictions,
        probabilities=probabilities,
        classes=classes,
        schema_warnings=warnings
    )
