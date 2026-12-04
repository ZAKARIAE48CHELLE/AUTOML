# WP7 — Evidence-checked explanations

| Status | Iteration | Depends on | Acceptance / milestone |
|---|---|---|---|
| ☐ To do | It. 3 | WP1, WP4 · E2 real runs | I2 |

> Source: [E3 roadmap §6](../E3_ROADMAP.md) · spec `Correction/Zakariae/Etudiant_3_Agentic_AI_v2.docx`

- **Goal:** no number without a real source.
- **How:**
  1. Resolve `subject_ref` (`execution:<id>`, `run:<id>`, `profile:<dsv>`) through typed clients.
  2. Build an **evidence pack**: `[{id:"ev1", source_type:"run", source_id:"run_rf_01", facts:{"f1":0.821, …}}]`.
  3. The LLM writes the text **citing `[ev1]`** and using only those facts.
  4. **Number check:** regex-extract all numbers from the text and compare them to the evidence values (with rounding tolerance). Any unknown number → repair (≤2) → otherwise return a fact-only template explanation.
  5. Missing results / failed worker → "résultat indisponible", **zero metrics** (spec scenario 5).
  6. **Delete the hardcoded XGBoost text now**, even before the LLM exists (return a deterministic template built from evidence).
- **Tests:** LLM cassette that invents "0.95" → rejected; empty run → no numbers in the reply.

## Progress log
- _(date — what was done, PR link)_
