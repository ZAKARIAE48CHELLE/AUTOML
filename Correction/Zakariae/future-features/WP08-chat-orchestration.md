# WP8 — Chat orchestration + ConversationState

| Status | Iteration | Depends on | Acceptance / milestone |
|---|---|---|---|
| ☐ To do | It. 1 (read-only) → 3 | WP1, WP3 (WP4 for L1/L2 tools) | J1 read-only assistant |

> Source: [E3 roadmap §6](../E3_ROADMAP.md) · spec `Correction/Zakariae/Etudiant_3_Agentic_AI_v2.docx`

- **Goal:** contextual chat bound to project, dataset and execution, using the tools.
- **How:** loop of §4.2; `ConversationState(project_id, mode, context_refs, turns[-N:])`. **It. 1:** read-only tools only (L0) on the real E1 profile, which is your **J1 deliverable**. **It. 3:** add L1/L2 tools.
- **Fix the frontend bug:** the `create_proposal` action must carry a **real** `goal_id` (parse the goal first, then return it in `ProposedAction.ref`).
- **Data minimization:** prompts contain schema, types, aggregates and missing-value rates; **never preview rows** unless an explicit opt-in flag is set.

## Progress log
- _(date — what was done, PR link)_
