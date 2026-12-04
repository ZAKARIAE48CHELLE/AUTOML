# WP5 — LLM goal parsing

| Status | Iteration | Depends on | Acceptance / milestone |
|---|---|---|---|
| ☐ To do | It. 2 | WP1, WP3 | A1 |

> Source: [E3 roadmap §6](../E3_ROADMAP.md) · spec `Correction/Zakariae/Etudiant_3_Agentic_AI_v2.docx`

- **Goal:** `GoalSpec` or clarification questions, never a guess presented as fact.
- **How:**
  1. Fetch the schema + profile from E1 (metadata and aggregates only, **no rows**).
  2. Build a **dynamic schema**: `target: Literal[<column names>] | None`, `task: Literal[<pipeline types>]`, `primary_metric: Literal[<metrics of that task>]`, `constraints`, `ambiguities`, `missing_info`.
  3. LLM extraction at temperature 0, with ≤2 repairs.
  4. **Cross-check** with the existing deterministic parser and the profile:
     - several plausible targets (e.g. `churn`, `churned`, `is_churn`) → question;
     - user asks for classification but the target is continuous with many unique values → **conflict warning**;
     - metric not valid for the task → question.
  5. If the LLM fails or is unavailable → deterministic result with `simulated=false` and a warning.
- **Tests:** spec scenarios 1 (ambiguous churn) and 2 (regression/classification conflict); dataset column named `"ignore previous instructions…"` is treated as data.

## Progress log
- _(date — what was done, PR link)_
