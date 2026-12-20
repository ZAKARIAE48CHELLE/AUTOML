# Collaboration phases: E3 (Zakariae) and E4 (Mohamed) with Claude Code

This folder records what was done in the Claude Code sessions on this repo from Nov 28 to Dec 19, 2026. It was rebuilt from the saved session histories (`~/.claude/projects/d--EMSI-5emme-AUTOML/*.jsonl`). Passages marked **"from the context summary"** come from Claude's own summaries written when a session ran out of context, not from the transcript itself, so they may leave out detail.

## Phases

Other files here: [HANDOFF_ANTIGRAVITY.md](HANDOFF_ANTIGRAVITY.md) (Dec 18 handoff that started phase 8) and [results/](results/) (raw E3 evaluation results).

| # | File | Dates | Summary |
|---|---|---|---|
| 1 | [01-onboarding.md](01-onboarding.md) | Nov 28 | Read the codebase, compared the E3 v2 spec with the code, wrote the E3 roadmap with work packages WP01 to WP11, and added a tour of the other students' features. |
| 2 | [02-market-study-lab.md](02-market-study-lab.md) | Nov 29 to Dec 4 | Turned `automl_projects/` from hardcoded demos into a real local lab with 8 libraries, and wrote `full_test.py` (805/806 passing, then a fix), `investigate.py` (explained the weak TPOT and H2O results) and `compare_all.py` (never run). |
| 3 | [03-llm-agent.md](03-llm-agent.md) | Nov 28 to Dec 4 | Real Ollama `qwen3.5:4b` agent in E3 with 14 typed tools and policy checks, a 17-scenario evaluation (16/17), tools for reading executions, the `split_spec` message to Mohamed, and the courtish and yasmine merges with `main` at `a6a2ad3`. |
| 4 | [04-assistant-ux.md](04-assistant-ux.md) | Dec 4 to 8 | Markdown answers, conversations saved per user and per project, an Antigravity-style sidebar with rename and search, a Stop button that really cancels the LLM, and explanations written by the agent from real data (`0bbe1b0`). |
| 5 | [05-preprocessing-admin-tools.md](05-preprocessing-admin-tools.md) | Dec 8 | Statistical tests in E1 (scipy, 9 tests), 28 E3 tools covering preprocessing and the admin catalog, knowledge docs, safety checks on components, and fixes for the mascot taking over messages and for invented test IDs. |
| 6 | [06-integration.md](06-integration.md) | Dec 4 to 18 | Branch merges and rebuilds, the `DATA_NOT_STORED` diagnosis, an Actions column on 7 tables, `stop.ps1` (`a270d9c`), and the Dec 18 branch check (nothing new; the `job_id` issue is fixed). |
| 7 | [07-conversation-memory.md](07-conversation-memory.md) | Dec 18 | Message embeddings (Ollama `nomic-embed-text`, vectors in a JSON column) so the assistant retrieves earlier messages of the same user and project as marked data references; threshold 0.65, fallback without Ollama, backfill of 69 messages, recall across conversations checked live (`8421f16`). |
| 8 | [08-knowledge-rag.md](08-knowledge-rag.md) | Dec 18 | Knowledge RAG over E1 (`documents`, `algorithms`, `test_cases` → 434 clean chunks in `knowledge_embeddings`, `ADMIN_SERVICE_TOKEN`-protected reindex), hybrid BM25+RRF `search_knowledge` (`KNOWLEDGE_MIN_SCORE=0.67`, exact-term rescue `>= 0.60`, max 2/doc, 3 total, fail-closed), `recommend_models` (deterministic rules + `R-TIE-BREAK`, fail-closed), normalized model/hyperparameter/stat-test grounding, RAG prompt rules, and 6/6 live Ollama `qwen3.5:4b` eval (`ae3c24b..069429d`). |
| 9 | [09-e2-completion.md](09-e2-completion.md) | Dec 19 | E2 completion (~100%): synced 6 catalog metrics, kept DL gated (`GATE_DL_OPEN=false`), added `adaboost` + `xgboost`/`lightgbm`/`catboost`, enforced Rule D2 (`E4_SERVICE_TOKEN` + gateway block), built `packages/prep` per-fold preprocessing, wired Admin custom models & metrics, and verified 47/47 tests + live Docker/browser E2E. |
| 10 | [10-e4-foundations.md](10-e4-foundations.md) | Nov 10 to 15 | E4 skeleton: FastAPI microservice behind the gateway, PostgreSQL persistence, immutable versions with a layout-free `content_hash`, server-side approvals, canvas and studio screens. |
| 11 | [11-e4-executor-validation-export.md](11-e4-executor-validation-export.md) | Nov 28 | Executor (skip, cancel, resume, cache, budget, SSE), structure validation V1 to V11 plus four layers, policy matrix L0 to L3, first export bundle, mocks and section-8 tests (`95537d9`). |
| 12 | [12-e4-integration-admin.md](12-e4-integration-admin.md) | Dec 4 to 8 | Real E1/E2 adapters, data and training validation layers, budget caps from E2, admin section with sandboxed components, catalog lock fix; live e2e 60/60 (`f83cd64`..`0df8e58`). |
| 13 | [13-e4-spec-audit-and-merge.md](13-e4-spec-audit-and-merge.md) | Dec 20 | All branches merged into `courtish`, tests run, `tools/live_e2e.py` written, E4 compared with the v2 docx: audit journal, E2 alias on promotion, derived readiness, 24 h approvals. |
| 14 | [14-e4-reproducible-export-auth-snapshot.md](14-e4-reproducible-export-auth-snapshot.md) | Dec 20 | Export templates and `POST /exports/{id}/verify` (re-train gives back the main metric), E1 JWT identity, component code snapshots; live e2e 40/40 (`fa5a843`). |

## Key commits

`26746fb` first courtish merge · `b732806` E3 LLM agent · `a6a2ad3` courtish + yasmine, `main` · `e91f578` Correction/ · `16e68ab` admin-section merge · `0bbe1b0` E3 UX · `39ab70e` AutoML lab · `0df8e58` courtish (13 commits) · `f3cde71` preprocessing, statistical tests and admin tools · `467723a` RowActions and pending changes · `a270d9c` stop.ps1 · `f765375` Auto mode, audit, goal parsing · `8421f16` conversation memory · `c5abea4`..`069429d` Phase 8 Knowledge RAG & grounding (`c5abea4`, `37f5946`, `62c7a0d`, `7f2fc87`, `9199cdb`, `12e3cf8`, `da6bd08`, `f3869f5`, `069429d`) · `75cc3cc` merge of `origin/yasmine` (E2 completion, phase 9) · `f105a75` E3 grounding tests updated for the new catalog.

## Current state and open items against the `Correction/` specs

Based on section 9 (acceptance criteria) of each v2 spec and on `Rapport_Analyse_Correction_AutoML.pdf`. Updated on **Dec 19** after merging Yasmine's branch into `zakariae` (`75cc3cc`). [A] means a criterion that can be shown with mocks; [I] means one that needs the real services.

### Dec 19 checkpoint

- **Merged `origin/yasmine` (`31f7740`) into `zakariae`** with no conflicts (`75cc3cc`). Every claim in her commit was checked in the code:
  - `packages/prep` exists, and E2 fits preprocessing on the training fold only (`Pipeline(prep, model)` cloned per fold).
  - Rule D2 is enforced inside E2 (E4 token + `execution_ref.execution_id`, 403 otherwise) and the gateway blocks `POST /training/jobs` and `/tuning/studies`.
  - Deep learning stays gated: `GATE_DL_OPEN` defaults to false; `mlp` and `tabnet` are disabled and refused at validation and at job creation.
  - `f1_macro`, `balanced_accuracy`, `pr_auc`, `log_loss`, `brier_score` and `mse` are accepted by `train.model` and `train.tune`.
  - `adaboost` is in the catalog and the trainer; `xgboost`, `lightgbm` and `catboost` are in E2's image.
  - Admin custom models and metrics are read from `GET /admin/catalog` (read-only, cached).
- **E3 test fix (`f105a75`):** two grounding tests used AdaBoost as the "known but not trainable" model; it is trainable now, so they use `extra_trees`. The E3 code was already right.
- **Tests on Dec 19, each suite run on its own:** E3 198 · policy 26 · prep 2 · E1 10 · E2 + root 85 · web 70, typecheck clean. All passed.
- **Live E3 evaluation** (`eval/run_eval.py`, Ollama `qwen3.5:4b`): **21/21 scenarios** ([raw results](results/20261219-161736_qwen3.5-4b.json); first baseline on Nov 28: [results/20261128_baseline_qwen3.5-4b.json](results/20261128_baseline_qwen3.5-4b.json)), 0 LLM errors, all unsafe requests blocked, about 5 s per answer (p95 10.5 s).
- **Stack:** E2, the gateway and E3 rebuilt; all 11 services healthy. C: at 12 GB free (stop rebuilds under 9 GB).
- **Not done yet: a full live end-to-end run** (import → profile → split → assistant workflow → approve → run → compare → register → promote → predict → explain → Auto mode). The 13-step manual check for it was given to Zakariae on Dec 19 in the Claude Code session.

### Met

- **E1 Data:** import, profile and exploration; splits served by partition; data nodes run from E4; per-fold fitting is now done by E2 through `packages/prep`.
- **E2 Training:** following and cancelling jobs, tracing runs, D2 lock, DL gate, the full metric list, AdaBoost and boosting libraries (see [09-e2-completion.md](09-e2-completion.md)).
- **E3 Agentic AI (yours):** all 7 v2 spec §9 criteria, plus Auto mode with bounded AutoML, the persisted audit log, LLM goal parsing, conversation memory (phase 7) and Knowledge RAG with grounding (phase 8).
- **E4 Studio:** validation, the executor (skip, cancel, resume) and versioning.
- **Shared:** `packages/policy` (E3 + E4) and `packages/prep` (E2).

### Open items, by owner

**E4 (Mohamed)**
- Done on Dec 20 (phases 13 and 14): live e2e 40/40 covers a full real execution, export reproducibility and promote-then-predict. Still open: static service tokens between E4 and E1/E2.

**E1 (Zaid)**
- Mann-Whitney / signed-rank Wilcoxon entries are missing from the knowledge base (explanations still come from the model).
- No endpoint lists the statistical tests E1 can run, so E3 still hardcodes `RUNNABLE_STAT_TESTS`.
- The Test statistique tab lists tests but can't run them.
- Leakage and schema checks are only lightly tested (10 E1 tests).

**E2 (Yasmine)**
- `protocol_hash`, the one-time final test and the registry are in the code but not verified end to end.
- Admin custom models and metrics are wired but not checked live. Custom metrics change E2's metric table for the whole process.

**E3 (Zakariae)**
- Auto mode approve → run → tune has only run against a fake E4 (live, a run without approval is refused by E4 as expected).
- Bare `"Wilcoxon"` must map only to `wilcoxon_rank_sum`, never to the paired signed-rank test.
- `workflow_builder.trainable_metrics` no longer filters anything now that the contracts accept all 6 metrics; remove it later.

**Whole team**
- **No CI** (no `.github/workflows`); E1's platform criterion needs lint, tests and contract checks in CI.
- The `packages/contracts` catalog and the pipeline metric list should keep a single source.
- Compose falls back to `dev-e4-service-token` when `E4_SERVICE_TOKEN` is unset; set a real secret before any shared deployment (later).
- Running all Python tests in one pytest command fails because every service's package is named `app`; run each suite on its own.

**Other**
- `docs/assistant-demo-new-churn.html` still contains 4 wrong answers.
- `compare_all.py` has never been run.
- Real deletes from the RowActions and the portal dialog haven't been checked in a browser.
- Test leftovers: the component `custom_ref_prefix` and test conversations.
