# Phase 11: E4 Executor, Validation and Export

Dates: Nov 28, 2026 (adapter alignment follow-up Dec 4)  
Branch: `yasmine` then `courtish` (E4 owner: Mohamed)  
Source: rebuilt from `git log` (`95537d9`, `c10fcb8`) and `E4_TASKS.txt` Part 1 (tasks 1 to 7, all ticked).

## Context
Spec iteration 2 and 3: the executor is the only execution lane, validation must be the same on the server as in the web client, and the export must be a real bundle with checksums.

## What Was Done

### 1. Executor against mocks (`services/e4-studio-service/app/executor.py`)
- Topological order, per-node status over time.
- A failed node makes its descendants `skipped`; independent branches keep running.
- Idempotent cancel (active jobs cancelled on E2, running nodes `cancelled`, waiting ones `skipped`).
- `reuse_from_execution_id`: unchanged nodes are `cached`; `eval.final_test` is never recomputed (the test set is single-use).
- `budget_exceeded` stops the node; `Idempotency-Key` on creation means a retry never creates a duplicate.
- Live Server-Sent Events with resume through `Last-Event-ID`.

### 2. Backend validation equal to the web client (`validation.py`)
- Structure rules V1 to V11: DAG, port types and cardinality, required inputs, parameter schema, shared split lineage (V5), same protocol for a comparison (V6), final test after a comparison (V7), register after a final test (V8), node types exist in the catalog (V9), size limits (V10), metric in the pipeline type (V11).
- Aggregated four-layer report: structure (E4), data (E1), training (E2), policy (E3 package executed by E4).

### 3. Approvals and policy
- Policy matrix L0 to L3 by mode (Auto, Guided, Expert) from `packages/policy`; E4 applies it server-side before any execution (`403 APPROVAL_REQUIRED`).
- L3 approvals are individual and consumed on use.

### 4. Reproducible export (first version)
- Zip with `manifest.json`, `workflow.json`, locked requirements, one script per node in execution order, README, `run.sh`, `report.json` and `SHA256SUMS`.
- Parameters injected as escaped JSON string literals, never as code; deterministic zip (sorted entries, fixed timestamps).
- Scripts were still placeholders; this is closed in phase 14.

### 5. Mock services and tests
- `services/e-mocks` (E1/E2 internal endpoints) and `tests/test_e4_studio.py`: one test per scenario of section 8 of the spec, plus persistence across a restart.

## Verification
- All section 8 scenarios covered by `tests/test_e4_studio.py` on mocks.
- Spec [A] criteria met: reject cycles and port mismatches, executor ordering/failure/cancel/resume, edits saved as a new version.
