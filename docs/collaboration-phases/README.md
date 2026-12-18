# Collaboration phases: E3 (Zakariae) with Claude Code

This folder records what was done in the Claude Code sessions on this repo from Nov 28 to Dec 18, 2026. It was rebuilt from the saved session histories (`~/.claude/projects/d--EMSI-5emme-AUTOML/*.jsonl`). Passages marked **"from the context summary"** come from Claude's own summaries written when a session ran out of context, not from the transcript itself, so they may leave out detail.

## Phases

| # | File | Dates | Summary |
|---|---|---|---|
| 1 | [01-onboarding.md](01-onboarding.md) | Nov 28 | Read the codebase, compared the E3 v2 spec with the code, wrote the E3 roadmap with work packages WP01 to WP11, and added a tour of the other students' features. |
| 2 | [02-market-study-lab.md](02-market-study-lab.md) | Nov 29 to Dec 4 | Turned `automl_projects/` from hardcoded demos into a real local lab with 8 libraries, and wrote `full_test.py` (805/806 passing, then a fix), `investigate.py` (explained the weak TPOT and H2O results) and `compare_all.py` (never run). |
| 3 | [03-llm-agent.md](03-llm-agent.md) | Nov 28 to Dec 4 | Real Ollama `qwen3.5:4b` agent in E3 with 14 typed tools and policy checks, a 17-scenario evaluation (16/17), tools for reading executions, the `split_spec` message to Mohamed, and the courtish and yasmine merges with `main` at `a6a2ad3`. |
| 4 | [04-assistant-ux.md](04-assistant-ux.md) | Dec 4 to 8 | Markdown answers, conversations saved per user and per project, an Antigravity-style sidebar with rename and search, a Stop button that really cancels the LLM, and explanations written by the agent from real data (`0bbe1b0`). |
| 5 | [05-preprocessing-admin-tools.md](05-preprocessing-admin-tools.md) | Dec 8 | Statistical tests in E1 (scipy, 9 tests), 28 E3 tools covering preprocessing and the admin catalog, knowledge docs, safety checks on components, and fixes for the mascot taking over messages and for invented test IDs. |
| 6 | [06-integration.md](06-integration.md) | Dec 4 to 18 | Branch merges and rebuilds, the `DATA_NOT_STORED` diagnosis, an Actions column on 7 tables, `stop.ps1` (`a270d9c`), and the Dec 18 branch check (nothing new; the `job_id` issue is fixed). |
| 7 | [07-conversation-memory.md](07-conversation-memory.md) | Dec 18 | Message embeddings (Ollama `nomic-embed-text`, vectors in a JSON column) so the assistant retrieves earlier messages of the same user and project as marked data references; threshold 0.65, fallback without Ollama, backfill of 69 messages, recall across conversations checked live (`8421f16`). |

## Key commits

`26746fb` first courtish merge · `b732806` E3 LLM agent · `a6a2ad3` courtish + yasmine, `main` · `e91f578` Correction/ · `16e68ab` admin-section merge · `0bbe1b0` E3 UX · `39ab70e` AutoML lab · `0df8e58` courtish (13 commits) · `f3cde71` preprocessing, statistical tests and admin tools · `467723a` RowActions and pending changes · `a270d9c` stop.ps1 · `f765375` Auto mode, audit, goal parsing · `8421f16` conversation memory.

## Current state and open items against the `Correction/` specs

Based on section 9 (acceptance criteria) of each v2 spec and on `Rapport_Analyse_Correction_AutoML.pdf`. Checked on Dec 18 by searching the code and from results verified in earlier sessions; no full end-to-end workflow was run that day. [A] means a criterion that can be shown with mocks; [I] means one that needs the real services.

**Across the whole project**
- **No CI** (no `.github/workflows`). E1's platform criterion requires CI to run lint, tests and contract checks.
- **No `packages/prep`:** E2 doesn't fit E1's preprocessing settings fold by fold. It drops non-numeric columns and median-fills the rest.
- **No `packages/policy`:** the approval matrix lives in E3 (`/policy/matrix`) and in `packages/contracts`, not in the separate package the report asks for.
- **Job creation isn't locked to E4:** E2 doesn't require an execution reference, and the gateway exposes `/training/*` publicly. This goes against decision D2.
- **Deep learning (a PyTorch MLP in `dl_models.py`) is already in E2,** although the report says to add it only after milestone J3, once every [A] and [I] criterion passes.

**E1 Data:** import, profile and exploration are met; splits are served by partition. Leakage and schema checks are only lightly tested (5 E1 tests). Fold-by-fold fitting ([I]) is **not met**. Data nodes running from E4 is met.

**E2 Training:** following and cancelling jobs, and tracing runs, are met; `protocol_hash`, the one-time final test, the registry and predict are in the code but weren't verified end to end. "Jobs can only be created by E4" ([I]) is **not met**. Training runs from E4 once the dataset is re-imported (`DATA_NOT_STORED`).

**E3 Agentic AI (yours):** met:
- Goal or clarifying question, and the target is never guessed.
- A plan rejected by validation can't run.
- Unsafe requests are refused (3/3).
- Plans become real E4 versions.
- Numbers are checked against their evidence.
- Running without approval is refused.

Still open:
- The policy package isn't shared with E4.
- **Invented IDs aren't rejected** (seen in the Dec 8 demo).
- No pytest evaluation suite (only `eval/run_eval.py`).
- Auto mode with the bounded AutoML (3-model portfolio, then tuning the best) isn't built.
- Custom models can't be trained by E2.

**E4 Studio:** validation, the executor (skip, cancel, resume) and versioning are met. A full real execution was blocked only by `DATA_NOT_STORED`. Export reproducibility and promote-then-predict are in the code but not checked.

**Other open items:**
- `docs/assistant-demo-new-churn.html` still contains 4 wrong answers.
- `ADMIN_SECRET_KEY` and `ADMIN_SERVICE_TOKEN` are missing from `.env`.
- Disk space on C: was low (14.3 GB on Dec 4).
- `compare_all.py` has never been run.
- Real deletes from the RowActions and the portal dialog haven't been checked in a browser.
- Test leftovers: the component `custom_ref_prefix` and test conversations.
- Running all the Python tests in one pytest command fails, because every service's code package is named `app` (run each suite on its own).
