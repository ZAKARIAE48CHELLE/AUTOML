# Phase 12: E4 Integration with E1/E2/E3 and the Admin Section

Dates: Dec 4 to 8, 2026  
Branch: `courtish` (`f83cd64`, `be10db5`, `b9ff85e`, `0df8e58`, `467723a`)  
Source: rebuilt from `git log`, `E4_TASKS.txt` and the saved project notes of Dec 6.

## Context
Spec milestones J1 and J2: run on real E1 and E2 routes, not only mocks, and add the shared declarations the product needed (custom statistical tests, models, metrics, LLM providers, studio components).

## What Was Done

### 1. Real adapters (`adapters.py`)
- Nodes call the real routes with the executor service token, `execution_ref` and `Idempotency-Key = execution_id:node_id:attempt`: `GET /dataset-versions`, `POST /splits`, `POST /preprocessing/specs`, `POST /training/jobs`, `POST /tuning/studies`, `POST /experiments/compare`, final evaluation and `POST /models/registry`.
- Data layer through E1 `POST /preprocessing/validate`, training layer through E2 `POST /training/validate`, budget caps from E2 `GET /training/resources` (local caps only when E2 is not configured).
- Fixes found while integrating: job id fallback (`job_id` or `id`), project/task/target passed to E2, split partitions read by E2 from E1.

### 2. Admin section (`services/admin-service`, `services/sandbox-runner`, `/admin` page)
- Shared declarations: E1 statistical tests (LaTeX), E2 models and metrics, E3 LLM providers (encrypted key), E4 studio components.
- E4 merges them into its catalog (`admin_catalog.py`); component code runs only in the sandbox runner container (separate network, capped output, no secrets visible).

### 3. Stability
- The admin catalog sync and every reader share one re-entrant lock, so a request never sees a half-synced catalog (`0df8e58`, with a concurrency test).
- Row actions and list pages in the web app (`467723a`).

## Verification
- Live stack end-to-end: 60/60 checks on Dec 6 (script was a temporary file, rewritten in phase 13 as `tools/live_e2e.py`).
- Open at the end of the phase: promotion not yet setting the alias on E2, export scripts still placeholders, `CURRENT_USER` hardcoded, no audit journal.
