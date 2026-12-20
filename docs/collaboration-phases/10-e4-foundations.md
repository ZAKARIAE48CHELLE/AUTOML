# Phase 10: E4 Foundations — microservice skeleton, persistence, approvals, canvas

Dates: Nov 10 to 15, 2026  
Branches: `main`, `yasmine` (E4 owner: Mohamed)  
Source: rebuilt from `git log` (`8848ae5`, `b5c9c91`, `a5d957a`, `550a40a`, `4247eda`) and `E4_TASKS.txt`; no session transcript exists for this phase.

## Context
The v2 E4 spec (`versions_corrigees/Etudiant_4_Visual_Workflow_MLOps_v2.docx`) asks E4 to be the visual workflow studio and the single execution lane of the product. Iteration 0 of the spec: schemas (`NodeType`, `WorkflowSpec`, `WorkflowVersion`, `Execution`), a node catalog, a static canvas and an executor skeleton.

## What Was Done

### 1. Backend skeleton
- `services/e4-studio-service` as one FastAPI microservice among four (E1 to E4) behind an Nginx gateway (`8848ae5`).
- Uniform `ApiError` bodies `{code, message, details, request_id}`, health routes `/health/live` and `/health/ready`.

### 2. Persistence
- PostgreSQL multi-database setup, one database per service (`b5c9c91`, `a5d957a`), later `e4_*` document tables (workflows, versions, approvals, executions, exports, promotions, idempotency keys) so state survives a restart.

### 3. Versions and approvals
- Immutable workflow versions with a `content_hash` computed from the spec without the layout (`ui`), so moving a node never changes the hash (`550a40a`).
- Approvals recorded server-side, tied to the `content_hash`, an operation class (L0 to L3), a budget and an expiry.

### 4. Web studio
- Canvas with palette, editor, review, executions, export and registry screens; all pipeline types, a shape palette, an interactive grid and "code to pipeline" (`4247eda`).

## Verification
- Backend pytest suite from `8848ae5` on (microservice tests), web tests with the mock layer.
- Spec criteria reached at this point ([A], mock only): create/save/reload a workflow, immutable versions, hash insensitive to layout.

## Not done yet
- Executor, structure validation V1 to V10, export bundle and the real E1/E2 adapters (phase 11 and 12).
