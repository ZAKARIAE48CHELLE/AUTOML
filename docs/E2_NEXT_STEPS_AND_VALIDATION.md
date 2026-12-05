# E2 Training Service — Roadmap & Validation Checklist

**Location:** `docs/E2_NEXT_STEPS_AND_VALIDATION.md`  
**Scope:** `services/e2-training-service`, `packages/contracts`, `services/e4-studio-service` (integration), and `tests/`  
**Purpose:** Actionable step-by-step plan to move E2 from synthetic/isolated execution to a full production-grade, E1-connected, E4-orchestrated ML/DL training and inference service, with concrete validation criteria for each step.

---

## Current Status Summary

### Already Completed
- FastAPI service (`services/e2-training-service/app/main.py`), SQLAlchemy persistence, MLflow tracking, Optuna HPO (`hpo.py`), model registry & versioning (`registry/service.py`), and `GATE_DL_OPEN` governance gate.
- `protocol_hash` sealing and `422 PROTOCOL_MISMATCH` enforcement on `POST /experiments/compare`.
- **Evaluation metrics (Completed):**
  - Classification: `accuracy`, `balanced_accuracy`, `precision`, `recall`, `f1`, `f1_macro`, `roc_auc`, `pr_auc`, `brier_score`, `log_loss`.
  - Regression: `rmse`, `mae`, `mse`, `r2`, `mape`, `smape`.
  - Clustering: `silhouette`, `davies_bouldin`, `calinski_harabasz`.
  - Synced in `packages/contracts/catalog.json` and `hpo.py` (`MINIMIZE_METRICS`), verified by `tests/test_e2_metrics.py`.

### Remaining Gaps to Close
1. Training/tuning still uses `_generate_synthetic_dataset(...)` instead of real datasets, splits, and preprocessing from E1.
2. Final test evaluation (`evaluate_final_test` / `handle_eval_final_test`) discounts validation scores instead of running real inference on the sealed test partition.
3. Real-time inference (`app/inference/engine.py`) truncates/pads inputs to 3 features, uses non-deterministic `hash(val)` for strings, and does not apply the training preprocessing pipeline or load PyTorch artifacts.
4. Only 10 of 33 models in `packages/contracts/models.json` are wired in `app/engine/trainer.py`; unsupported `model_id`s silently fall back to `RandomForest`.
5. Training/tuning endpoints execute synchronously inside HTTP requests, and `e4-studio-service` (`POST /executions`) is still a simulated executor that does not yet dispatch to E2's `/internal/nodes/*` endpoints.

---

## Step 1 — Connect E2 to Real E1 Data & Train-Only Preprocessing (Anti-Leakage)

### Goal
Replace synthetic dataset generation with real dataset ingestion from E1 (`e1-data-service`), applying E1's golden anti-leakage rule: **split first, fit preprocessing on `train` only, transform `val` and `test`**.

### Tasks
1. **E1 Data Client in E2**
   - Add an HTTP client (configured via `E1_SERVICE_URL`) or shared dataset volume reader to fetch:
     - Dataset file / version metadata (`GET /dataset-versions/{version_id}`),
     - Split specification (`GET /splits/{split_id}`),
     - Preprocessing specification (`GET /preprocessing/specs/{preprocess_spec_id}`).
2. **Deterministic Splitting & Train-Only Preprocessing**
   - Apply `split_spec` (`stratified`, `group`, `time`, `random`) using `seed` to produce `train`, `val`, and `test` partitions.
   - Build a `scikit-learn` `ColumnTransformer` / `Pipeline` from `preprocess_spec` steps (`impute_median`, `impute_mean`, `impute_most_frequent`, `drop_columns`, `onehot`, `ordinal`, `standard_scale`, `minmax_scale`, `pca`, `date_features`).
   - Call `.fit_transform(X_train)` **only** on `X_train`, and `.transform()` on `X_val` and `X_test`.
3. **Bundle Preprocessor + Estimator**
   - Save the fitted preprocessor alongside the trained model (e.g., as a single `sklearn.pipeline.Pipeline` in `.joblib`, or a paired preprocessor artifact for PyTorch `mlp`).
4. **Real Final Test Evaluation**
   - Update `POST /experiments/{id}/final-evaluation` (`main.py`) and `handle_eval_final_test` (`nodes/handlers.py`) to load the saved artifact and evaluate it on the real sealed `X_test, y_test` partition.
   - Remove `_generate_synthetic_dataset(...)` from production training/tuning paths.

### Validation Checklist (Step 1)
- [ ] **No data leakage test:** Verify with a test dataset containing `NaN`s and skewed values that the imputer/scaler statistics (`mean_`, `median_`) equal `X_train` statistics and do **not** include `X_val` or `X_test`.
- [ ] **Split strategy tests:** Verify `stratified` preserves class ratios, `group` keeps all rows of the same `group_column` in one split, and `time` keeps `max(train.time) <= min(val.time) <= min(test.time)`.
- [ ] **Real final test:** Verify `eval.final_test` returns metrics computed on `X_test, y_test` (not `val_score * 0.985` or `val_score - 0.02`), and sets `test_evaluated = True`.
- [ ] **Protocol integrity:** Verify changing `split_id` or `preprocess_spec_id` changes `protocol_hash` and triggers `422 PROTOCOL_MISMATCH` in `/experiments/compare`.

---

## Step 2 — Fix Real-Time Inference & Input Schema Persistence

### Goal
Make `POST /inference/predict` (`app/inference/engine.py`) run real predictions on arbitrary user schemas using the exact preprocessing pipeline from training.

### Tasks
1. **Persist `input_schema` Automatically on Registration**
   - In `registry/service.py` (`register_model_version`), store the dataset's feature column names, types, and nullable flags from the parent run/dataset version if not manually provided.
2. **Remove 3-Feature Truncation & Non-Deterministic String Hashing**
   - Replace `validate_and_prepare_features()` in `app/inference/engine.py` so incoming JSON `records` are aligned by `input_schema` column names into a DataFrame/array and passed directly through the saved preprocessor + model pipeline.
   - Remove the `hash(val) % 1000` encoding and `row[:3]` truncation, as well as the hardcoded `tenure_months` churn heuristic fallback.
   - Return clear `schema_warnings` for missing/extra/unknown-category columns without crashing.
3. **Support PyTorch / ONNX / TorchScript Artifacts in Inference**
   - Update `get_model_from_registry()` so registered `mlp` (`.pt` / `.onnx` / `.joblib` wrapper) models load and predict properly.

### Validation Checklist (Step 2)
- [ ] **Wide dataset test:** Train on a CSV with 10+ mixed numeric and categorical columns, register the model, and call `POST /inference/predict` with realistic JSON records; verify predictions succeed without truncation.
- [ ] **Process restart determinism:** Verify string categories produce identical predictions across separate Python processes (no `hash()` dependency).
- [ ] **Schema warnings test:** Send a record missing an optional column or containing an unseen category; verify `schema_warnings` reports it cleanly.
- [ ] **DL inference test:** With `GATE_DL_OPEN=true`, train and register `mlp`, then call `POST /inference/predict` and verify real model predictions are returned.
- [ ] **Latency benchmark:** Re-run `python services/e2-training-service/benchmark_performance.py` and confirm P95 latency remains `< 20 ms`.

---

## Step 3 — Close Model Coverage Gaps & Remove Silent Fallback

### Goal
Align `app/engine/trainer.py` with `packages/contracts/models.json` and `docs/E3_MODELS_CATALOG_KNOWLEDGE_BASE.md` so every enabled model works for real and unsupported models fail explicitly.

### Tasks
1. **Remove Silent `RandomForest` Fallback**
   - In `get_estimator()` (`trainer.py`), raise a clear `ValueError(f"Unsupported model_id: {model_id}")` for unimplemented models instead of silently training `RandomForest`.
   - In `GET /models/catalog`, mark any unimplemented extension models (e.g., `image_classification`, `text_classification`, `recommendation`, `forecasting` if out of scope) with `disabled: true` unless implemented.
2. **Wire Remaining Tabular & Unsupervised Models**
   - Supervised tabular: `catboost`, `linear_svm` (`LinearSVC` / `SVC(probability=True)`), `naive_bayes` (`GaussianNB`).
   - Clustering (`clustering`): `kmeans`, `gaussian_mixture`, `dbscan`, `agglomerative` — evaluated using `compute_clustering_metrics(X, labels)`.
   - Anomaly detection (`anomaly_detection`): `isolation_forest`, `local_outlier_factor`, `one_class_svm`.
   - Optional tabular DL/AutoML (if dependencies installed): `tabnet`, `autogluon_tabular`.
3. **Cross-Validation & Diagnostics**
   - Add K-Fold / StratifiedKFold support when `cv_folds > 1` in `split_spec` to populate `metrics_std` (already in `ExperimentRun` schema).
   - Store lightweight diagnostics (`learning_curve` / feature importances / confusion matrix) on the run where applicable.
4. **Harden `handle_eval_compare`**
   - Enforce `protocol_hash` consistency in `handle_eval_compare` (`nodes/handlers.py`) just like `POST /experiments/compare` does.

### Validation Checklist (Step 3)
- [ ] **No silent fallback:** Requesting an unimplemented `model_id` fails with an explicit error rather than running `RandomForest`.
- [ ] **Per-family smoke tests:** Every enabled `model_id` in `GET /models/catalog` trains, logs metrics, and serializes an artifact without error.
- [ ] **Clustering & Anomaly tests:** Clustering runs produce `silhouette`, `davies_bouldin`, and `calinski_harabasz`; anomaly detection runs produce valid anomaly scores/labels.
- [ ] **Cross-validation test:** Running with `cv_folds=5` populates `metrics_std` on `ExperimentRun`.
- [ ] **DAG compare guard:** `handle_eval_compare` rejects runs with mismatched `protocol_hash`.

---

## Step 4 — Asynchronous Training Jobs & E4 Studio Orchestration

### Goal
Prevent HTTP timeouts on real datasets and wire `e4-studio-service` so workflows in the UI execute E1 $\rightarrow$ E2 end-to-end.

### Tasks
1. **Async Background Execution in E2**
   - Convert `POST /training/jobs` and `POST /tuning/studies` to enqueue work in a background worker (`BackgroundTasks` or Celery/RQ worker) and return immediately with `status="queued"` / `"running"`.
   - Update `TrainingJobModel.progress` during epochs / Optuna trials and write execution logs to `logs_ref`.
   - Enforce `budget.max_minutes` timeouts and support job cancellation.
2. **Real E4 $\rightarrow$ E1/E2 Execution Wiring**
   - Replace the simulated executor in `services/e4-studio-service/app/main.py` (`POST /executions`) so it walks the DAG topologically:
     - Calls E1 for `data.*` nodes,
     - Calls E2's `/internal/nodes/train-model`, `/internal/nodes/train-tune`, `/internal/nodes/eval-compare`, `/internal/nodes/eval-final-test`, and `/internal/nodes/model-register`, passing `split_id`, `preprocess_spec_id`, `run_id`, etc. via `req.inputs`.
   - Stream real node progress events to `GET /executions/{id}/events` (SSE).

### Validation Checklist (Step 4)
- [ ] **Non-blocking API:** `POST /training/jobs` and `POST /tuning/studies` return immediately; polling `GET /training/jobs/{id}` shows progression from `queued` $\rightarrow$ `running` $\rightarrow$ `succeeded`.
- [ ] **Budget enforcement:** A tuning study exceeding `max_minutes` or `trials` caps is stopped/rejected cleanly.
- [ ] **E4 DAG end-to-end:** Launching a `quick_train` or multi-model comparison workflow via `e4-studio-service` triggers E2's `/internal/nodes/*` endpoints and produces real `ExperimentRun` and `ModelRegistry` records.

---

## Step 5 — Cross-Service Validation & End-to-End Integration Suite

### Goal
Verify that all validation layers (`structure`, `data`, `training`, `policy`) and the full user journey work reliably together.

### Tasks
1. **Cross-Check E1 References in `/training/validate`**
   - In `POST /training/validate`, query E1 (when `E1_SERVICE_URL` is configured) to verify `split_id` and `preprocess_spec_id` exist, belong to the same `dataset_version_id`, and match the requested `task`/`target`.
2. **Full End-to-End Test Suite**
   - Add integration tests in `tests/` covering:
     1. CSV upload & profile in E1 $\rightarrow$ preprocessing spec $\rightarrow$ split creation.
     2. Training 2+ models + Optuna tuning in E2 on that real split.
     3. Comparing runs on Leaderboard (and verifying `PROTOCOL_MISMATCH` when split/metric differs).
     4. Running `eval.final_test` on the sealed test slice.
     5. Registering the winning model, promoting to `production`, and calling `POST /inference/predict`.

### Validation Checklist (Step 5)
- [ ] **Validation gate test:** `/training/validate` returns `T_*` errors for unknown `split_id`, invalid `params`, incompatible `primary_metric`, closed `GATE_DL_OPEN`, or over-cap `budget`.
- [ ] **Full pytest suite passes:**
  ```powershell
  python -m pytest tests/ -v
  ```
- [ ] **Linter passes with 0 errors:**
  ```powershell
  python -m ruff check --select E,F,W --ignore E501 services/e2-training-service/app/
  ```
- [ ] **UI smoke check:** Verify `TrainingCenter`, `ModelCatalog`, `Experiments`, and `Registry` in `apps/web` work end-to-end against live E1 + E2 + E4 services.
