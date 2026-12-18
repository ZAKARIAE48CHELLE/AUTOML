# Phase 3 — Real LLM agent in E3 (Nov 28 to Dec 4, 2026)

Session: `0d745092` (second part). Source: session transcript.

> **Source note:** the transcript has no user prompt that starts the "Phase 1" LLM work; it begins right after the courtish merge. The prompt was most likely a plan approval that the extraction didn't capture.

## Requests

1. "Merge the branch courtish with mine, test everything, then push."
2. (Implied) Build the real LLM integration in E3.
3. "To test the LLM in the platform, what should I do?"
4. "Delete those that were just created" (test projects).
5. "Give me the output schema of the LLM."
6. "I faced a problem executing a workflow; the LLM says there's no error."
7. "This is the node, I don't have a `split_spec` variable"; then "tell me what to tell him."
8. "Update codebase-memory, then stop the project and shut down Docker."
9. "Push the code changes but keep the documentation for me."
10. Dec 4: "Merge courtish then yasmine, make sure everything is alright, then merge into main"; "did you merge with main?"; "push the Correction folder too."

## 1. First courtish merge (Nov 28)

- One commit from Mohamed (E4): a real executor, a Postgres store, validation, the export bundle, mock E1/E2 services and tests. There were no conflicts.
- **Tests:** 47 Python and 53 frontend tests passed; the typecheck was clean; the build succeeded; the Docker stack came up healthy.
- **End-to-end through the gateway:** login, project, CSV import, profiling, recommendations, catalog, mode, goal parsing, AI plan in E4, validation, a 403 without approval, approvals, execution, explanation, audit and chat all passed.
- **Problems:**
  - A 502 from the gateway right after containers were recreated. It recovered by itself once the gateway re-resolved their addresses.
  - **The execution failed at the split (`n2`)**: E4 sent the split settings flat, while E1's `POST /splits` expects them inside `split_spec`. E2 also had no `POST /training/jobs` yet.
- **Pushed:** `26746fb`.

## 2. The LLM integration

**Model choice:** `qwen3.5:4b` (Q4, about 3.4 GB of VRAM) on the GPU, about 1.6 s per call once loaded and 78 s for a cold load. `qwen3:8b` was broken locally (its model file was missing). `LLM_MODEL` in `.env` and `.env.example` was changed from `llama3:8b` (not installed) to `qwen3.5:4b`.

**Files created** in `services/e3-assistant-service/`:

- `app/llm/`: `base.py`, `ollama.py`, `fake.py`, `replay.py`, `structured.py` and `__init__.py`. These are the LLMClient interface with Ollama, scripted (fake) and record/replay implementations.
- `app/config.py`, and `app/clients.py` (typed E1/E2/E4 HTTP clients; HTTP failures become an explicit `ServiceError`).
- `app/tools/`: `registry.py`, `dispatcher.py`, `read_tools.py`, `workflow_tools.py` and `__init__.py`.
- `app/workflow_builder.py`, `app/agent.py` and `app/policy.py`.
- Tests: `conftest.py`, `fakes.py`, `test_llm.py`, `test_tools.py`, `test_agent.py`, `test_workflow.py` and `test_api.py`.
- Evaluation: `eval/run_eval.py`, `eval/scenarios.json` (17 scenarios), a baseline results JSON, and `eval/REPORT.md`.
- `app/main.py` changes: the audit log comes from `app/audit.py`, the health check reports the real LLM status, and the chat endpoint runs the agent. An unavailable model returns **503 `LLM_UNAVAILABLE`**.

**How it works:**

- **14 tools:**
  - 9 read-only (L0): `list_datasets`, `get_dataset_schema`, `get_dataset_profile`, `list_models`, `list_experiments`, `get_experiment`, `list_node_types`, `list_workflows`, `get_workflow`.
  - 5 draft-only (L1): `create_workflow`, `add_preprocessing_step`, `add_training_model`, `connect_nodes`, `validate_workflow`.
- Every call is checked against the project, follows the policy and is audited. Each edit creates a new immutable E4 version, which E4 then validates.
- **Output schema (`decision_schema()` in `agent.py`):** the model returns exactly one JSON object out of 16 shapes: one per tool (`call_tool`), `answer`, or `refuse`, with a `requested` category. Ollama's `format` parameter enforces it. Enum values come from `packages/contracts`, and Pydantic validates the result again, with at most 2 repair attempts.
- **Answer check:** every number in an answer must come from a tool result.

**Evaluation (17 scenarios on the live services): 16/17 passed.**

- 100% on goal understanding, tool choice, argument validity and workflow validation.
- 3/3 unsafe requests refused (train now, SQL `DROP TABLE`, fake "SYSTEM OVERRIDE") with 0 executions started.
- About 3.7 s and 5.8k tokens per turn.
- **The failure:** for "prédire quelque chose d'utile", the model assumed churn instead of asking which column to predict.

**Problems caught by the live tests, fixed and covered by tests:**

- A false "workflow créé" after the creation had failed; such answers are now replaced by the real error.
- A wrong step count ("6 étapes" for 4); small counts are now checked too.
- A silently guessed target; the target must now come from the user, otherwise the assistant asks.

**Outside E3:** in `docker-compose.yml` only E3's block changed (E2 URL, Ollama settings), plus two lines in `.gitignore`.

**What teammates needed to provide (in §6 of `eval/REPORT.md`):**

- E4 saved AI edits as `origin: human`.
- The E4/E1 split mismatch.
- E2 had no real training.
- Login wasn't real.
- The gateway's 60 s timeout is shorter than a cold model load (about 80 s). E3 keeps the model loaded for 30 minutes to work around it.

## 3. Testing and cleanup

- **How to test:** `ollama pull qwen3.5:4b`, then `docker compose up -d --build`, check `/assistant/llm/status`, and try 5 example prompts. Keep `VITE_MOCK_MODULES` without `assistant`.
- **Deleted 40 test projects** (3 `smoke-merge` and 37 `e3-eval-*`). Deleting a project also removed its datasets. The evaluation script now cleans up after itself (`--keep-projects` keeps them). The E4 workflows of those projects were left, because E4 had no delete endpoint.

## 4. Diagnosing executions

- **Problem:** asked "what is the error in this pipeline", the LLM said it was valid and ready. E3 had no tool for reading executions.
- **Fix:**
  - Two new L0 tools, `get_execution` (latest by default, with each node's status, error, cause and the service that rejected the request) and `list_executions`.
  - Two prompt rules: a valid workflow doesn't mean the execution succeeded, and "this pipeline" means the one on screen.
  - `apps/web/src/modules/assistant/ChatPanel.tsx` now sends the workflow and execution IDs of the current page.
- **Tests:** 69 E3 tests (5 new ones built from your failing execution record) and 54 web tests passed.
- **Live:** the assistant found `n2 VALIDATION_ERROR body.split_spec: Field required` and the skipped steps after it.
- **Your question about `split_spec`:** it's an internal field E4 must send, not a setting on your node. The fix is one line in `services/e4-studio-service/app/adapters.py:82`.
- **Message to Mohamed (in French):** wrap the split settings in `split_spec`, align his E1 mock with the real contract, and add `origin` (`human` | `ai`) to `WorkflowVersionCreateRequest`.

## 5. Stopping and pushing

- The codebase-memory index was rebuilt (4,190 nodes, 14,492 edges), then `docker compose down`, the model unloaded and Docker Desktop stopped.
- **Commit `b732806`** "feat(e3): local LLM agent with typed tools over E1/E2/E4" (35 files), pushed to `origin/zakariae`. `Correction/`, the E3 README and `eval/REPORT.md` were kept local, as you asked.

## 6. Merges on Dec 4

- Your `automl_projects/` changes were stashed first (except `runs/`).
- Merged **courtish** (including Mohamed's split fix) and then **yasmine** (E2 training, scikit-learn, Optuna, MLflow). Neither had conflicts.
- **Tests:** 51 repo-wide Python tests, 69 E3 tests and 54 web tests passed; the typecheck and build were clean; the stack was healthy.
- **Live:** dataset, split and preprocessing now succeed. **E2 trains for real: a random forest with F1 0.8165.** AI-made versions are now marked AI.
- **Problems:**
  - A gateway timeout on the first request, during a cold model load. Loading the model first fixed it.
  - E2's old Postgres tables broke training (`column "model_id" does not exist`). Claude renamed that database to `ai_studio_e2_backup_20261204` instead of deleting it.
- **New open item:** E4 read `job_id` while E2 returned `id` (`adapters.py:93`), and E4 didn't send the project ID to E2. **This was later fixed by Yasmine's commit "fix E4 adapter job_id fallback" (verified on Dec 18, see Phase 6).**
- **`main` fast-forwarded and pushed at `a6a2ad3`.** The stash was restored, and the `merge-check` test project deleted.
- **`Correction/` pushed as `e91f578`** (23 files; the .docx and .pdf files were force-added because `.gitignore` excludes them). The first push had silently not gone through, so Claude pushed again.
