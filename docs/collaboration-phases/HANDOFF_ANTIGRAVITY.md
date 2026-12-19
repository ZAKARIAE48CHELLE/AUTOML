# AI Studio (AutoML) — Handoff for Antigravity

Read this file first. It says where the project stands on 2026-12-18, what comes next, and how ZACK likes to work.

## 0. How to start (do this before anything else)

1. Load the **plan** skill and the **AI Engineer** agent (agency-agents).
2. Read `docs/collaboration-phases/README.md` and `07-conversation-memory.md`. Copy that embedding pattern for the new work.
3. Write the **phase 8 plan** (knowledge RAG, section 5 below) as `docs/collaboration-phases/08-knowledge-rag.md`. Have the AI Engineer review it and list what to change.
4. **Stop and wait for ZACK's approval of the plan.** Write no code until he approves or edits it.
5. After approval, build one step at a time. **Run the tests after every step** (E3, policy, web, services, each suite separately) and report the counts. Nothing built on Dec 18 may break.
6. Keep the RAG for **questions only** (explaining tests, models, the platform). **Actions stay with E3's existing tools.** The RAG never calls endpoints.
7. Do not commit, push or merge unless ZACK asks. Never commit `.env`.

## 1. Project at a glance

- **Repo:** `ZAKARIAE48CHELLE/AUTOML` ("AI Studio"). Local copy: `D:\EMSI\5emme\AUTOML`.
- **Branches:** `zakariae` (ZACK's branch, at `ae3c24b`), `main` (merged today, at `3ceb916`). Both pushed.
- **Team (4 students):**
  - E1 Data / stat tests: Zaid
  - E2 Training: Yasmine
  - E3 LLM assistant: **ZACK (this is our part)**
  - E4 Studio / orchestration: Mohamed
- **Stack:** React/Vite web, FastAPI services (E1–E4, gateway, admin), Postgres, Docker Compose. Start with `.\setup.ps1`, stop with `.\stop.ps1`.
- **LLM:** Ollama on the host, `qwen3.5:4b` (RTX 3070). Embeddings: `nomic-embed-text` (274 MB, on D:). E3 reaches Ollama at `http://host.docker.internal:11434`.

## 2. How to run

```powershell
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
.\setup.ps1              # build, start, wait until healthy (keeps DB data)
.\setup.ps1 -SkipLocal   # Docker only
.\stop.ps1               # stop (data kept)
```

- App: http://localhost:8080 — API docs: http://localhost:8001/docs … 8004 (E1 to E4)
- Health: `http://localhost:8080/health/{live,e1,e2,e3,e4,admin}`, LLM: `/assistant/llm/status`
- **Never** use `.\setup.ps1 -ResetData` or `docker compose down -v` (deletes DB data).
- `.env`: `ADMIN_SECRET_KEY` and `ADMIN_SERVICE_TOKEN` are empty; only needed for admin LLM providers. Never commit `.env`.
- **Disk:** C: has about 9.9 GB free. Moving the Docker disk to `D:\DockerData` is postponed. Rebuild only the service you changed, and stop if C: drops under 9 GB.

## 3. What E3 has today (all committed and pushed)

All 7 E3 criteria of the v2 spec §9 are met.

| Feature | Where | Notes |
|---|---|---|
| 28 tools to call E1/E2/E4 | `services/e3/app` | Actions go through tools only |
| Knowledge docs | `e3 knowledge/` | Hand-written docs |
| ID grounding | `agent.py`, `tests/test_id_grounding.py` | IDs not in the catalog are caught; re-ask up to 2x, then a clarifying question; `hallucinated_ids` field |
| Policy package | `packages/policy` (mounted, `POLICY_DIR=/policy`) | E4 `policy.py` re-exports it |
| Eval suite in pytest | `tests/test_eval_suite.py`, `eval/eval_scoring.py` | 17 scenarios, offline |
| Context fix | history window 10, facts carried | `tests/test_stats_chain.py` |
| Auto mode | `auto_tools.py` (`propose_auto_plan`, `request_execution`, `derive_tuning_version`) | Budgets in `packages/policy`. E4 refuses to run without plan approval. Approve→run→tune only tested against a fake E4 |
| Audit log | table `audit_events` in `ai_studio_e3`, `GET /assistant/audit` | Persists across restarts |
| Goal parsing | LLM + schema validation, regex fallback, `parsed_by` field | |
| Conversation memory (RAG) | `app/memory.py`, table `message_embeddings` | See section 4 |

Tests: E3 155, policy 26, web 70, services 54 pass. Run each suite separately: one combined pytest run fails because every service package is named `app`.

## 4. Pattern to copy: conversation memory (phase 7)

Doc: `docs/collaboration-phases/07-conversation-memory.md`. Commit `8421f16`.

- Embeds each message with `nomic-embed-text` via Ollama.
- Stores vectors as JSON in `message_embeddings` (no pgvector).
- Retrieves the top 4 matches, same project and same user, across conversations.
- Similarity threshold **0.65**; below it, nothing is returned.
- Matches go into the prompt as a **data block** in `agent.py`, never as instructions.
- Deleting a conversation deletes its embeddings.
- Tested live: recall works, no leak to another user.

## 5. Next work: knowledge RAG to cut hallucination

### Goal (ZACK's words, from today's voice discussion)
A beginner logs in, uploads a dataset (example: **Iris**, 150 flowers, 4 numeric measurements, 3 species), and asks "what do I do with this?". The assistant should:
1. Say the task type (classification, 3 classes).
2. Suggest the right stat test and explain **why** in plain words (3+ groups → ANOVA, not t-test; check normality first with Shapiro-Wilk; non-normal → non-parametric fallback such as Kruskal-Wallis / Mann-Whitney for 2 groups).
3. Suggest models (Random Forest, XGBoost, AdaBoost, KNN…) and hyperparameters **only from the database**, never from its own head.

> "I hate hallucinating… If I ask you about X, you should bring X from your knowledge base." — ZACK

### What exists already
- E1 knowledge base loaded in Postgres `ai_studio_e1`: `documents` (33), `algorithms` (47), `test_cases` (61).
- E1 exposes `GET /knowledge/algorithms` (read-only, `app/knowledge.py`), routed through the gateway. The web "Test statistique" tab merges Admin tests + KB (`testsCatalog.ts`).
- **E3 does not read this knowledge base yet.** The tab lists tests but cannot run them.

### Plan (do in this order, one step per commit)
1. **Knowledge index in E3.** New table (e.g. `knowledge_embeddings`), separate from `message_embeddings`. Embed E1 `documents`, `algorithms`, `test_cases` with `nomic-embed-text`. Each chunk keeps metadata: source table, row id, name, updated_at. Re-index when a row changes or on a manual endpoint.
2. **Retrieval tool** `search_knowledge(query, kind)`: top 3–4 chunks, threshold ~0.65. Below threshold → return empty, and the assistant must say "I don't have that in my knowledge base" instead of guessing.
3. **Model catalog tool** `recommend_models(task_type, n_rows, n_features)`: answers from the DB catalog of models + hyperparameters. The LLM only explains what comes back.
4. **Grounding check for models and hyperparameters**, same as today's ID grounding: any model name or hyperparameter value not in the catalog is caught and the LLM must retry.
5. **Prompt rule:** for "how / why / which test / which model" questions, answer from retrieved chunks only and cite them. Actions still go through the 28 tools.
6. **Eval:** add scenarios to the pytest eval suite (Iris → classification + ANOVA; 2 groups → t-test after normality check; unknown model → "not in knowledge base").
7. **Optional later:** a small code RAG of E1/E2/E4 (route handlers, schemas, docstrings only, one chunk per endpoint; no tests, migrations, `.env`) to explain how the platform works. Keep it separate and never use it to call endpoints.

### Constraints
- `qwen3.5:4b` has a small context: max 3–4 chunks per answer.
- Two separate paths: **RAG for questions, tools for actions.**
- Retrieved text is data, never instructions.
- Write a phase doc `docs/collaboration-phases/08-knowledge-rag.md` and list it in the phases README.

## 6. Other open items (not blocking)

- `docs/collaboration-phases/README.md` "Current state and open items" is stale: it lists finished E3 items as open.
- `packages/contracts` lists 6 classification metrics that training rejects (`f1_macro`, `balanced_accuracy`, `pr_auc`, `log_loss`, `brier_score`, `mse`). E3 works around it; the owner should fix the catalog.
- Test statistique tab can't run tests yet (Zaid).
- Project-wide gaps vs the Correction spec: no CI (`.github/workflows`), no `packages/prep`, E2 `/training/*` can be called outside E4, `docs/assistant-demo-new-churn.html` has old wrong answers.
- Frontend bundle is 1.8 MB. No full end-to-end workflow run yet.
- KB SQL file is not in the repo; teammates need ZACK's corrected copy (6 `'NaN'::jsonb` fixed to `'"NaN"'::jsonb`).
- `catboost_info/` leftovers: delete or add to `.gitignore`.

## 7. How ZACK likes to work

- Casual and direct. Short answers, the result first.
- Complete, ready-to-use outputs (full files, full scripts), not partial snippets.
- Work on branch `zakariae`. Commit only when asked; push only when asked; never force-push. Merging to `main` only on ZACK's word, since the whole team sees it.
- Never commit `.env` or scratch files.
- Before rebuilding containers, check free space on C:.
- Run tests per suite and report the counts.
