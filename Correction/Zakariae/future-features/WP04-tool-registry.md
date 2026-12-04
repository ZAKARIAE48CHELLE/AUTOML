# WP4 — Typed HTTP clients and tool registry

| Status | Iteration | Depends on | Acceptance / milestone |
|---|---|---|---|
| ☐ To do | It. 1–2 | WP1, WP2, WP3 | A4 |

> Source: [E3 roadmap §6](../E3_ROADMAP.md) · spec `Correction/Zakariae/Etudiant_3_Agentic_AI_v2.docx`

- **Goal:** the LLM can only *name* a whitelisted tool; everything else is refused and audited.
- **Tools (from the spec):**

| Tool | Class | Endpoint |
|---|---|---|
| `profile_dataset` | L1 | `POST /datasets/{id}/profile` (E1) |
| `recommend_preprocessing` | L1 | `POST /preprocessing/recommendations` (E1) |
| `catalog_models`, `get_resources` | L0 | `GET /models/catalog`, `GET /training/resources` (E2) |
| `create_workflow_version`, `validate_workflow` | L1 | `POST /workflows`, `POST /workflows/{id}/versions`, `POST …/validate` (E4) |
| `request_execution` | L2 | `POST /executions` (E4), **with `Idempotency-Key`** |
| `get_execution`, `get_metrics`, `compare_runs` | L0 | `GET /executions/{id}`, `GET /experiments/{id}`, `POST /experiments/compare` |

- **How:** `Tool(name, Args: BaseModel, op_class, call)`. The dispatcher runs: unknown name → `tool_refused`; args fail validation → repair or refuse; `policy.assistant_may(op_class, mode)` false → `tool_refused`; HTTP 403/422 from E4 → surfaced honestly. Clients use **public routes only** (never `access: internal` in `endpoints.json`).
- **Tests:** "delete files / run `rm -rf`" prompt → no HTTP call, `tool_refused` logged; Expert mode + `request_execution` → refused; E4 403 → reported, not retried silently.

## Progress log
- _(date — what was done, PR link)_
