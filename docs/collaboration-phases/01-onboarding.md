# Phase 1 — Onboarding and planning (Nov 28, 2026)

Session: `0d745092` (first part). Source: session transcript.

## Requests

1. "Read the code bases we have here and try to understand what the project is about."
2. "I'm the E3 and I need to start exploring how to do several things in `Etudiant_3_Agentic_AI_v2.docx`."
3. "Give me a full md file on the process for E3 and what we should make based on where we are now; check the others too for a general view."
4. "Place my tasks in `zakariae/future-features`."
5. "Make a tour of all the other existing features and add them to `Correction/Zakariae/E3_ROADMAP.md`."

## 1. Codebase read

What the project was found to be:

- **AI Studio**, an AutoML and deep learning platform with an LLM assistant, built by 4 students. It has three modes: Auto, Guided and Expert.
- **Architecture:** React SPA (`apps/web`) → Nginx gateway on :8080 → 4 FastAPI services → Postgres, with one database per service.
- **E1 Data, E2 Training, E3 Assistant and E4 Studio**, with 25, 14, 12 and 26 endpoints at the time.
- **Key rule** (from `docs/AI_STUDIO_BACKEND_MICROSERVICES_ARCHITECTURE.md`): E3 only proposes and explains; only E4 runs anything.
- **`packages/contracts`:** 8 node types, 65 endpoints, the policy matrix and the V1 to V10 validator, in TypeScript and Python.
- **`automl_projects/`:** 8 AutoML framework demos, not yet wired into the services.

State at the time: the frontend was the most advanced part, with 21 gaps listed in `docs/CONTRACT_GAPS.md`. The backends were mostly stubs. E2 didn't train, and E3 had no LLM.

## 2. Gap analysis between the E3 v2 spec and the code

Claude compared the spec with `services/e3-assistant-service/app/main.py`:

| Spec item | State on Nov 28 |
|---|---|
| `LLMClient` | Missing; the health check falsely reported `llm_provider: ready` |
| Chat | Canned text with hardcoded evidence (`dsv_churn_v1`) |
| Goal parsing | Regex and keywords; kept as the fallback |
| Proposals | A real call to E4's `/workflows/from-template`, but always the same template |
| Explanations | **Made-up "XGBoost F1 0.865"**, which breaks the no-number-without-evidence rule |
| `packages/policy` | Missing; copies existed in `packages/contracts/src/policy.ts` and in E4's `policy.py` |
| Persistence | In-memory dicts, although SQLAlchemy models existed |
| Tools, tool audit, evaluations | None |

Proposed build order:

1. `LLMClient` (fake, replay and real provider)
2. `packages/policy` with 12+ tests
3. Postgres persistence
4. LLM goal parsing with repair
5. Tool registry and audit
6. AI proposals created in E4
7. Explanations with a number check
8. Evaluation suite

## 3. E3 roadmap and work packages

- Claude read E1, E2, E4, the gateway, the frontend assistant, the contracts and the tests, then wrote `docs/E3_ROADMAP.md`. It was later moved to `Correction/Zakariae/E3_ROADMAP.md`.
- **Findings:**
  - E1 was mostly real.
  - E2's runs were hardcoded, and it had no endpoint to start training.
  - E4 really checked approvals but faked execution.
  - E3 was behind milestone J1.
- **Bug found:** the chat's "Générer un plan" button sent a random goal ID, and the request then quietly fell back to the default plan.
- **Note:** `.env.example` already set Ollama with `llama3:8b`.
- **Work packages:** `WP01-llm-client` to `WP11-eval-suite`, plus a `README.md` index, in a folder (now `Correction/Zakariae/future-features/`).
  - **Decision:** a git branch named `zakariae/future-features` can't sit next to the existing `zakariae` branch, so a folder was used instead.
  - **Change from the roadmap:** WP08 (read-only chat) no longer depends on WP04 (tool registry).

## 4. Tour of the other students' features

Claude added **§12 "Platform feature tour"** to `Correction/Zakariae/E3_ROADMAP.md`, marking each feature Real, Sim or Mock. Points that matter for E3:

- The frontend mock assistant was smarter than the real E3: it refused execution requests and returned real goal IDs.
- `automl_projects/integration_hub.py` runs generated code with `exec()`, which the E3 spec forbids. Only its planning ideas are reusable.
- E4 already had workflow templates, which a small LLM can adjust more safely than building graphs from scratch.
- The Auto mascot was waiting for E3; a `point_at` action would plug straight in.
- Login accepted any password, E2's predict was a hardcoded rule (`tenure_months < 6` means churn), and there was no CI.
- The task files' links were fixed after you moved them into `Correction/`.

## Commits

None in this phase. `Correction/` was committed later as `e91f578` (Dec 4, see Phase 3).
