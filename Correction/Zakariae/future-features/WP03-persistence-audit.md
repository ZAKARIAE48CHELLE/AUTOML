# WP3 — Persistence and audit

| Status | Iteration | Depends on | Acceptance / milestone |
|---|---|---|---|
| ☐ To do | It. 1 | — | traceability (DecisionAudit) |

> Source: [E3 roadmap §6](../E3_ROADMAP.md) · spec `Correction/Zakariae/Etudiant_3_Agentic_AI_v2.docx`

- **Goal:** nothing important lives in dicts; every decision is traceable.
- **How:** use the existing `ConversationModel` / `MessageModel` / `ProposalModel`; add `GoalModel`, `ModeModel`, `AuditEventModel`, `LLMCallModel` (or one audit table with JSON payload). `audit.py` writes `proposal_created`, `tool_refused`, `mode_changed`, `llm_call`, `explanation_created`, with outcome/reason, latency and cost. `GET /assistant/audit` becomes the `DecisionAudit` view.
- **Remove seed data** from code (`p_churn` messages, `prop_churn_01`); move it to a fixture/seed script.
- **Tests:** data survives restart (same pattern as `test_e1_data_survives_restart`).

## Progress log
- _(date — what was done, PR link)_
