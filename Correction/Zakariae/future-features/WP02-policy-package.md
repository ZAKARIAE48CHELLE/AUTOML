# WP2 — `packages/policy` (pure library)

| Status | Iteration | Depends on | Acceptance / milestone |
|---|---|---|---|
| ☐ To do | It. 0–1 | — | A3 |

> Source: [E3 roadmap §6](../E3_ROADMAP.md) · spec `Correction/Zakariae/Etudiant_3_Agentic_AI_v2.docx`

- **Goal:** the single source of truth for "which approval does operation X need in mode M", imported by E4 and exposed by `GET /policy/matrix`.
- **How:** port `packages/contracts/src/policy.ts` (`requirements`, `satisfies`, `budget_needs`, `within_budget`, `missing_requirements`) to pure Python with **no I/O**, typed with dataclasses/Pydantic. Add:
  - `MATRIX` constant: classes × modes, with labels (used by `/policy/matrix`).
  - `assistant_may(op_class, mode) -> Decision`: what the **assistant** may do itself (L0/L1 OK; L2 only `request_execution` and never in Expert; L3 never).
  - Semantic version `__version__ = "1.0.0"` and a CHANGELOG.
- **Integration:** mount it like `packages/contracts` (`- ./packages/policy:/policy:ro`, `PYTHONPATH`), then ask **E4** to replace `app/policy.py` with imports (PR reviewed by E4).
- **Done when:** E4 uses it; `/policy/matrix` is generated from `MATRIX`; TS `policy.ts` has a parity test (same fixtures, same outputs).
- **Tests (exhaustive):**
  - 4 classes × 3 modes = **12 matrix tests**.
  - Auto **never** satisfies L3 with a plan or lineage approval.
  - Lineage approval: valid for an assistant-derived version within budget; invalid over budget; invalid for a user-edited version; never for L3.
  - Expired, revoked, wrong `content_hash`, wrong class → not satisfied.
  - Guided: step approvals must cover each L2 node; Expert: L2 = click.

## Progress log
- _(date — what was done, PR link)_
