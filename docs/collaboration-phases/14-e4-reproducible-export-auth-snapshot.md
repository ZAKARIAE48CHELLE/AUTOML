# Phase 14: E4 completion — reproducible export, user identity, component snapshots

Date: Dec 20, 2026  
Branch: `courtish`, pushed as `fa5a843`

## Context
The three open items of phase 13 (spec acceptance criteria and `E4_TASKS.txt` T1, T22, and "export whose bundle reproduces the main metric").

## What Was Done

### 1. Reproducible export
- Repository export templates written for `data.dataset`, `data.split`, `data.preprocess` and `train.model`, plus a shared `_runtime.py` (standard library only) in `packages/contracts/export_templates/`. E1 and E2, who own them in the spec, had never written them.
- `data.*` and `train.model` scripts re-run their step on E1/E2 with the recorded configuration and seed; `train.model` compares the main metric with the one recorded at export time (`manifest.expected_metrics`) and exits non-zero on a mismatch.
- `train.tune`, `eval.compare`, `eval.final_test` and `model.register` are deliberately not re-run (stochastic search, single-use test set, registry mutation); the manifest states it.
- New `POST /exports/{id}/verify` (`reproduce.py`) runs the bundle's own scripts for built-in node types (custom component code stays in the sandbox) and stores `reproducibility: {status, checks, errors}` in the manifest. Promotion records `reproducible: true` only when that status is `verified`.
- The bundle carries no secret: it needs `E1_SERVICE_URL`, `E2_SERVICE_URL` and `AISTUDIO_SERVICE_TOKEN` in the environment.

### 2. User identity (T1)
- `auth.py` verifies the E1 access JWT (HS256, shared `JWT_SECRET`) with the standard library; the actor of every audit event, approval, version and execution is the token's `sub`.
- Modes: no secret = dev user; secret set = a presented token must be valid (else 401); `E4_REQUIRE_AUTH=1` = a token is mandatory except health routes. The live event stream also accepts `?access_token=` because `EventSource` cannot set headers.
- Not done: E4 still calls E1/E2 with the static `E4_SERVICE_TOKEN`; real service tokens need changes inside E1 and E2.

### 3. Component snapshot (T22)
- Custom component code is frozen in each workflow version (`component_snapshots`) and in each execution; execution and export use the snapshot, so editing a component in the admin service no longer changes old versions.

## Verification
- `tests/test_e4_studio.py` and `tests/test_admin.py`: 39/39 (verification replay over real HTTP against the mocks, a mismatch is detected, templates cover every node type and ship no secret, JWT acceptance/rejection, snapshot survives an edit).
- Live e2e (`tools/live_e2e.py`): **40/40** on the rebuilt stack; a re-train on real E2 gave back exactly the recorded metric (`status: verified`); real E1 token accepted, garbage token 401.
- Full Python suite in the E2 image: 97 passed, 1 failed (`test_dl_models_unit_and_onnx_export`: a fresh image installs torch 2.16, which needs `onnxscript`; E2-owned, not changed). Web 74/74.

## Known limits (for the report)
- The bundle is not an offline proof: E1 and E2 must be reachable.
- Tuning, final test and registration are not replayed by design.
- Service-to-service tokens are still static.
