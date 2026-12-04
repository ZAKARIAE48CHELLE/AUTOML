# Zakariae (E3 — Agentic AI) · Future features

One file per E3 task, taken from [E3_ROADMAP.md](../E3_ROADMAP.md) (process, platform state, architecture).
Update the **Status** cell and the **Progress log** at the bottom of each file as you go.

| Task | Title | Iteration | Depends on | Criteria | Done |
|---|---|---|---|---|---|
| [WP1](WP01-llm-client.md) | `LLMClient` abstraction (Fake, Replay, Ollama) | It. 0–1 | — | foundation for A1, I2 | ☐ |
| [WP2](WP02-policy-package.md) | `packages/policy` (pure library) | It. 0–1 | — | A3 | ☐ |
| [WP3](WP03-persistence-audit.md) | Persistence and audit | It. 1 | — | traceability (DecisionAudit) | ☐ |
| [WP4](WP04-tool-registry.md) | Typed HTTP clients and tool registry | It. 1–2 | WP1, WP2, WP3 | A4 | ☐ |
| [WP5](WP05-llm-goal-parsing.md) | LLM goal parsing | It. 2 | WP1, WP3 | A1 | ☐ |
| [WP6](WP06-ai-proposals-e4.md) | AI plan proposals in E4 | It. 2–3 | WP1, WP2, WP4, WP5 | I1, A2 | ☐ |
| [WP7](WP07-evidence-explanations.md) | Evidence-checked explanations | It. 3 | WP1, WP4 · E2 real runs | I2 | ☐ |
| [WP8](WP08-chat-orchestration.md) | Chat orchestration + ConversationState | It. 1 (read-only) → 3 | WP1, WP3 (WP4 for L1/L2 tools) | J1 read-only assistant | ☐ |
| [WP9](WP09-auto-mode-automl.md) | Auto mode: bounded AutoML | It. 3 | WP6, WP7 · E2 training + E4 executor | Auto mode spec | ☐ |
| [WP10](WP10-frontend-e3.md) | Frontend items owned by E3 | It. 2–3 | WP5, WP6 | UI section 5 of spec | ☐ |
| [WP11](WP11-eval-suite.md) | Evaluation suite | It. 4 (start writing in It. 1) | WP1 (replay) + each WP | A1–A4, spec §8 | ☐ |

## Order of work
1. WP1 LLM client → WP2 policy → WP3 persistence + audit → WP8 read-only chat on real E1 profile (**J1**)
2. WP4 tools → WP5 goal parsing → WP6 proposals in E4 (**J2**)
3. WP7 explanations → WP9 Auto mode → WP10 UI (**J3**)
4. WP11 evals, security, docs (**J4**)

## Quick wins before anything else
- [ ] Remove the hardcoded "XGBoost F1 0.865" explanation in `services/e3-assistant-service/app/main.py` (rule violation).
- [ ] Fix chat `create_proposal` action: it sends a random `goal_id` that doesn't exist.
- [ ] Make `/health/ready` report the real LLM provider state.

## Needed from teammates
See [roadmap §7](../E3_ROADMAP.md): E2 real training jobs, E4 real executor + `packages/policy` import, team decision on the LLM provider (D11).
