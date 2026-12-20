# Phase 13: Merge of all branches, live e2e, and the E4 spec audit

Date: Dec 20, 2026  
Branch: `courtish` (Claude Code session)

## Context
Before completing E4, `courtish` had to contain every remote branch, the whole test suite had to run on the merged code, and E4 had to be compared with the v2 spec (`versions_corrigees/Etudiant_4_Visual_Workflow_MLOps_v2.docx`) to find what was still missing.

## What Was Done

### 1. Merges (no conflicts)
- `origin/main` (Phase 8 Knowledge RAG), `origin/yasmine` (E2 v2 fixes, confusion matrix UI, catalog metrics), `origin/zakariae` (E3 recheck fixes); `origin/ZaidHarboul25_pull_Branch` was already included.

### 2. Test run on the merged code
- Web: typecheck clean, 74/74.
- Python: E2/E4/gateway/admin/prep and E1 suites run inside the E2 image because the host lacks `optuna` and has a broken numpy/pandas pair; 88/88 then.
- E3: 220 passed; the one failure (`test_only_metrics_the_training_node_accepts_are_offered`) is a stale test: Yasmine's catalog change now accepts `f1_macro`. Not edited (E1 to E3 are out of scope).

### 3. Live end-to-end script
- The old live script had never been saved. `tools/live_e2e.py` was written: login, dataset import, workflow from template, four-layer validation, approval gate, execution, SSE resume, cached rerun, export, promotion, prediction, audit.
- First run on the merged stack: 36/36.

### 4. Spec audit: gaps found and closed
- **Audit journal** (spec `AuditAction`): new `GET /audit`; stored events for validation, approvals, execution requests, exports and promotions; `execution_finished` and `final_test_run` derived from the executions. Gateway route added.
- **Promotion sets the alias on E2** (`PUT /models/registry/{id}/alias`); an E2 refusal returns `502 ALIAS_FAILED` and the L3 approval is not consumed.
- **Readiness derived**, never stored: `draft`, then `validated` after a clean validation of the same `content_hash` and catalog version, then `approved` when active approvals cover the policy.
- **Approvals expire after 24 h** by default (spec); it was 7 days.
- Tests: 4 new tests, `tests/test_e4_studio.py` 27/27.

## Verification
- Live e2e 36/36 after rebuilding the E4 and gateway images.
- Remaining gaps listed for phase 14: export reproducibility proof, E1 JWT identity, component code snapshot.
