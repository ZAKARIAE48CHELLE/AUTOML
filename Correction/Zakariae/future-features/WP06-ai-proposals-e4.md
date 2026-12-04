# WP6 — AI plan proposals in E4

| Status | Iteration | Depends on | Acceptance / milestone |
|---|---|---|---|
| ☐ To do | It. 2–3 | WP1, WP2, WP4, WP5 | I1, A2 |

> Source: [E3 roadmap §6](../E3_ROADMAP.md) · spec `Correction/Zakariae/Etudiant_3_Agentic_AI_v2.docx`

- **Goal:** a real WorkflowVersion created by E3 inside a closed world, validated, with policy-computed approvals.
- **How:**
  1. Gather facts: `GET /catalog/node-types` (E4), `POST /preprocessing/recommendations` (E1), `GET /models/catalog?task=` + `GET /training/resources` (E2).
  2. The LLM outputs a **PlanDraft**: chosen preprocessing steps (subset of E1 recommendations), K models (subset of the catalog for the task), split strategy, tuning yes/no, budget, and a **rationale per node**.
  3. Deterministic **builder** turns the PlanDraft into a `WorkflowSpec` (nodes/edges/ports). The LLM chooses *what*; code builds *how*, so it can't produce broken ports.
  4. Validate locally with the node-type JSON Schemas (`packages/contracts/node_types/*.json`) plus `validator.ts` rules V1–V10 (port, or use `aistudio_contracts.py`), with ≤2 repairs.
  5. `POST /workflows` (origin=`ai`, `goal_id`), then `POST …/validate`; store `validation_report_ref`.
  6. `required_approvals = policy.requirements(spec, mode)`.
  7. **No silent fake fallback:** if E4 is down → 503 with an explicit error.
- **Tests:** unknown node type from the LLM → repaired, never sent to E4 (spec scenario 4); E4 validation error → proposal marked as invalid, never executable.

## Progress log
- _(date — what was done, PR link)_
