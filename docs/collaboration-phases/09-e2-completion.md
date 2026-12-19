# Phase 9: E2 (Training) Completion — `packages/prep`, Rule D2, AdaBoost, Boosting & Admin Models/Metrics

Date: Dec 19, 2026  
Branch: `yasmine`

## Context
Following the Dec 18 gap check against the v2 spec §9 acceptance criteria and `Rapport_Analyse_Correction_AutoML.pdf` (`E2_open_items_for_Yasmine.md`), E2 stood at ~59%. All 5 E2 items plus Admin custom models/metrics were implemented and verified end-to-end (team CI deferred for later).

## What Was Done

### 1. Shared 6 Metrics Catalog Sync
- `services/e2-training-service/app/engine/metrics.py` already computed `f1_macro`, `balanced_accuracy`, `pr_auc`, `log_loss`, `brier_score`, and `mse`.
- Added all 6 metrics to `properties.primary_metric.enum` in:
  - `packages/contracts/node_types/train.model.json`
  - `packages/contracts/node_types/train.tune.json`

### 2. Deep Learning Gate (Milestone J3)
- Verified `GATE_DL_OPEN` defaults to `"false"` in `services/e2-training-service/app/main.py` and `app/nodes/handlers.py`.
- Confirmed `GET /models/catalog` marks `deep_learning: true` models (`mlp`, `tabnet`) as `disabled: true` when `GATE_DL_OPEN=false`, and `/training/validate` rejects them with `T_GATE_DL` until J3.
- Verified live with temporary `GATE_DL_OPEN=true` that PyTorch `mlp` trains, evaluates, registers, and predicts end-to-end, then restored `GATE_DL_OPEN=false`.

### 3. AdaBoost & Boosting Dependencies
- Added `adaboost` (`AdaBoostClassifier` / `AdaBoostRegressor`, `n_estimators`, `learning_rate`) to `packages/contracts/models.json` and wired it in `services/e2-training-service/app/engine/trainer.py`.
- Added `xgboost>=2.1.0`, `lightgbm>=4.5.0`, and `catboost>=1.2.7` to `services/e2-training-service/requirements.txt` (and removed duplicate `torch` line) so all boosting models are enabled in Docker.

### 4. Enforce E4-Only Training Orchestration (Rule D2)
- Added `execution_ref` / `execution_id` fields to `TrainModelRequest` and `TuneModelRequest` in `services/e2-training-service/app/schemas.py`, and persisted `execution_id` on `ExperimentRunModel`.
- Added `_require_orchestrator()` in `services/e2-training-service/app/main.py` using constant-time `hmac.compare_digest` against `E4_SERVICE_TOKEN` and requiring `execution_ref.execution_id` on `POST /training/jobs` and `POST /tuning/studies` (`403 FORBIDDEN_INTERNAL`).
- Blocked external `POST /training/jobs` and `POST /tuning/studies` at `services/api-gateway/nginx.conf` (`403 FORBIDDEN_INTERNAL`) and added `Cache-Control: no-store` + `Vary: Accept` on `/__spa_index` to prevent browser cache collisions on SPA routes.
- Passed `E4_SERVICE_TOKEN=${E4_SERVICE_TOKEN:-dev-e4-service-token}` to both `e2-training-service` and `e4-studio-service` in `docker-compose.yml`.

### 5. Per-Fold Preprocessing (`packages/prep`)
- Created `packages/prep/py/aistudio_prep.py` (`build_preprocessor`) converting E1 `PreprocessSpec` steps (`drop_columns`, `impute_median`, `impute_mean`, `impute_most_frequent`, `onehot`, `ordinal`, `standard_scale`, `minmax_scale`, `pca`) into an unfitted scikit-learn `ColumnTransformer`, with numeric median fallback when no spec is provided.
- Created `packages/prep/tests/test_prep.py` and `tests/test_e2_prep_integration.py` verifying zero data leakage and unseen category handling.
- Updated `services/e2-training-service/app/engine/trainer.py` and `app/main.py` to fetch `PreprocessSpec` from E1, preserve raw DataFrames, clone & fit preprocessing inside each CV fold, and serialize `Pipeline(prep, model)` artifacts.
- Fixed `evaluate_on_test` for clustering (pass preprocessed features to `compute_clustering_metrics`), `_run_task` for `anomaly_detection` with `roc_auc`, and `validate_and_prepare_features` in `app/inference/engine.py` for `"true"`/`"false"` boolean string coercion.
- Mounted `./packages/prep:/prep:ro` (`PREP_DIR=/prep`) on `e2-training-service` in `docker-compose.yml`.

### 6. Admin-Declared Custom Models & Metrics
- Created `services/e2-training-service/app/admin_catalog.py` to sync `/admin/catalog` (`models` and `metrics`, 5s TTL).
- Wired custom sklearn model instantiation (`extra_trees`, `decision_tree`, `hist_gradient_boosting`, `bagging`, `sgd`, `elastic_net`, `lasso`, `svc`, `svr`, plus safe fallback) in `trainer.py` and custom metric scoring (`cohen_kappa`, `matthews_corrcoef`, `jaccard`, `explained_variance`, `median_absolute_error`, `max_error`) in `metrics.py`.

### Verification
- `python -m pytest packages/prep/tests/test_prep.py tests/test_e2_admin_custom_models.py tests/test_e2_d2_orchestration.py tests/test_e2_prep_integration.py tests/test_e2_real_data.py tests/test_e2_metrics.py tests/test_e2_fixes.py tests/test_e2_dag_nodes.py tests/test_e2_inference_step2.py tests/test_e2_models_step3.py tests/test_e4_studio.py -q` → **47 passed**.
- Live Docker + browser verification across binary/multiclass classification, regression, clustering, anomaly detection, Optuna tuning, Admin custom models (`decision_tree` + hyperparameters) and Admin custom metrics (`cohen_kappa`).

### Deferred
- **CI (`.github/workflows`)**: Kept for later per team decision.
