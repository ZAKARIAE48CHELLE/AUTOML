# WP9 — Auto mode: bounded AutoML

| Status | Iteration | Depends on | Acceptance / milestone |
|---|---|---|---|
| ☐ To do | It. 3 | WP6, WP7 · E2 training + E4 executor | Auto mode spec |

> Source: [E3 roadmap §6](../E3_ROADMAP.md) · spec `Correction/Zakariae/Etudiant_3_Agentic_AI_v2.docx`

- **Goal:** K=3 compatible models under the same protocol, comparison, then **derived versions** that add tuning of the best.
- **How:** the planner proposes K models (capped by the approval budget). After the execution finishes: `compare_runs` → pick the best by `primary_metric` + direction → create a derived version (+ `train.tune` on the best) → it is covered by the **lineage** plan approval if within budget, otherwise a new approval is needed. `eval.final_test` and `model.register`/promotion stay **individual L3**.
- **Depends on:** E2 real runs + E4 real executor (otherwise you only demo it on seeded/simulated data, which must be labelled as simulation in the UI).

## Progress log
- _(date — what was done, PR link)_
