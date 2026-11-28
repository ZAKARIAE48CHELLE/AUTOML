# E4 Workflow Studio & MLOps Service (`services/e4-studio-service`)

FastAPI microservice for Developer 4 (Visual Workflow Studio, DAG Engine & MLOps).

## Responsibilities
- 8 canonical DAG node types & starter pipeline templates (`/catalog/node-types`, `/catalog/templates`)
- Immutable workflow versioning with canonical SHA-256 content hashing (`/workflows`)
- Multi-layer validation (V1-V10) (`/workflows/{wf}/versions/{v}/validate`)
- Human-in-the-loop approvals tracking (`/approvals`)
- **Sole execution authority** (`POST /executions`)
- Server-Sent Events (SSE) progress streaming (`/executions/{id}/events`)
- Standalone reproducible project export bundles (`/exports`)
- Model promotion to staging & production (`/registry/promotions`)

## Running Locally
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8004 --reload
```
Interactive API documentation: `http://localhost:8004/docs`


## Executor, persistence, export

| Module | Role |
|---|---|
| `app/store.py` | PostgreSQL tables `e4_*` (workflows, versions, approvals, executions, exports, promotions, idempotency keys). State survives a restart. |
| `app/validation.py` | V1-V11, line-by-line port of `packages/contracts/src/validator.ts`. |
| `app/executor.py` | Topological run, failed → descendants `skipped`, idempotent cancel, `reuse_from_execution_id` (`cached`, `eval.final_test` never rerun), `BUDGET_EXCEEDED`. Executions cut by a restart are marked failed (`EXECUTOR_RESTARTED`). |
| `app/adapters.py` | Calls E1/E2 with the service token, `execution_ref` and `Idempotency-Key = execution_id:node_id:attempt`. |
| `app/export_bundle.py` | Deterministic zip: manifest, workflow, locked requirements, scripts from `packages/contracts/export_templates`, README, `run.sh`, `report.json`, `SHA256SUMS`. Download: `GET /exports/{id}/bundle`. |

`POST /executions` and `POST /exports` accept an `Idempotency-Key` header: a replay returns the first response.

Environment: `DATABASE_URL`, `E1_SERVICE_URL`, `E2_SERVICE_URL`, `E4_SERVICE_TOKEN` (shared with E1/E2), `E4_POLL_INTERVAL` (seconds, default 2).

Solo demo against the E1/E2 mocks (`services/e-mocks`, steer with `POST localhost:8092/_mock/config`):
```bash
docker compose -f docker-compose.yml -f docker-compose.mocks.yml up --build
```
Tests: `pytest tests/test_e4_studio.py` (one test per scenario of section 8 of the v2 doc).
