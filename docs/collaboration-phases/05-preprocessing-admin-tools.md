# Phase 5 — Preprocessing, statistical tests and admin tools (Dec 8, 2026)

Session: `404a0f1c` (second part).

> **Source note:** the request, your answers to the planning questions and the technical map at the start of this phase (admin-service routes, preprocessing routes, what E2 ignores) come from the **context summary** written when the session ran out of context at 15:14. The implementation and everything after it come from the transcript.

## Requests

1. "I have a part of the preprocessing, so I want the LLM to be able to do it and understand the code doing it… The Administration page lets everyone insert their own configs or instances; I want the LLM to read and use it. Plan and implement, with a short plan that lists what can be touched in other services."
   - **Your answer during planning** *(from the summary)*: "The LLM should be able to add new components and read those already inserted, to use them directly. For example, if the user asks for an ANOVA test and we already have it, the LLM should run it and return the output with an interpretation. In the Studio, the LLM should be able to create a new model if it doesn't exist, install the dependencies and make a node of that model."
   - **Choice:** "Tools + knowledge doc" for how the assistant understands the code.
2. "Give me a prompt to send to the assistant."
3. "It answered me with that" (a reply that came from the mascot).
4. "It's still giving me the same error, /plan, update what needs updating and fix the problem."
5. "Now I got this" (ANOVA "must be declared first").
6. "The ANOVA works, but the model seems lost in the context."
7. "I'm working in 'new Churn Prediction Pro'; tell me the sequence of prompts."
8. "Create an HTML of this conversation."

## Starting point *(from the context summary)*

- **Admin service** (`services/admin-service`, port 8005):
  - Kinds: tests, models, metrics, llm-providers, components.
  - Routes: `GET /admin/catalog`; CRUD on `/admin/{kind}`; `POST /admin/components/{id}/test` (runs in the sandbox); `GET /admin/llm-providers/{id}/secret` (internal only).
  - E3 already had `ADMIN_SERVICE_URL` and `ADMIN_SERVICE_TOKEN` in `docker-compose.yml`, but no code read them.
- **Preprocessing:** 19 step types in `packages/contracts/catalog.json`. E1 routes: `/preprocessing/catalog`, `recommendations`, `validate` (PP_* codes), `specs` (create, list, get) and `specs/{id}/preview`.
- **Declared statistical tests** were only a name and a LaTeX formula. Nothing ran them, and no service had scipy.
- **E2 ignores preprocessing specs:** `trainer.py` drops non-numeric columns and median-fills the rest.
- **E2 can't train custom models:** `is_model_available` only knows the models wired into `trainer.py`.

## What was built

**E1:**

- `services/e1-data-service/app/stat_tests.py` and `POST /dataset-versions/{id}/stat-tests/{test_id}`. It covers anova, kruskal, ttest, mannwhitney, chi2, pearson, spearman, shapiro and ks.
- A declared admin test is matched to one of these by its id or name. If the model swaps the column arguments, E1 fixes them.
- `scipy` added to E1's requirements. 4 tests at first, 5 later.

**E3** (`services/e3-assistant-service/app/`):

- `admin_catalog.py`: a cached copy of the admin catalog, modelled on E4's `admin_catalog.py` (5 s cache; keeps the last copy if admin is down). Plus config and an admin client.
- `tools/preprocessing_tools.py`: recommend, validate, save, preview and list steps, plus `read_knowledge`.
- `tools/admin_tools.py`: read admin declarations, run a statistical test, create a component, add a custom node, create a model.
- `knowledge/preprocessing.md` and `knowledge/admin.md`, written from the code.
- `add_preprocessing_step` (`workflow_tools.py`, `workflow_builder.py`) now accepts step parameters, for example `max_categories`.
- The registry now has **28 tools**. Tests are in `tests/test_admin_preprocessing.py`, with fakes extended.

**Component safety:**

- The assistant writes to the shared catalog only when your message asks it to create something.
- A component's code must define `run(inputs, params)` before it's saved. If its sandbox test fails, the component is deleted.
- The workflow is found first (by id or name). A retry reuses a component that already exists.
- `create_component` adds the node to the workflow itself and reports `added_to_workflow`.

## Problems hit and fixes

| Problem | Fix |
|---|---|
| The model put the numeric column in `x` instead of `value` for ANOVA | E1 accepts swapped roles |
| The H0 text didn't name the real columns | `stat_tests.py` now uses the column names |
| A prompt rule made the model ask for confirmation after you'd already asked | The rule was reworded |
| The model wrote `on_run(context, dataset)` and admin's 422 details were lost | Local signature check with a code example; admin validation details are passed through |
| Escape sequences got expanded while editing 3 files | Fixed directly |
| The model claimed a component was added when it wasn't | `create_component` adds the node and reports it |
| **Your prompt was answered by the Auto mascot**, not the assistant | Explained; the input goes in the Assistant panel |
| The mascot read `tenure_months` as containing "months", a near-typo of "montre" (show) | `apps/web/src/modules/auto/resolver.ts`: identifiers stay whole, and messages with more than 6 meaningful words go to the assistant; regression tests added |
| "ANOVA must be declared first" in project `p_9c7ae425`: the model invented the test ID `anova_tenure_months` and passed no columns | `admin_tools.py`: invented IDs are normalised to `anova`; columns are taken from your message; the 9 built-in tests are listed; prompt rule "call the test directly" |
| "cree le workflow" was caught by the mascot (a short message made only of interface words) | A message starting with an action verb (crée, fais, lance, ajoute, valide, explique, oui, ok, create, run, add…) always goes to the assistant |

## Tests and live results

- **E3:** 96, then 99, then **100** tests passed. **E1:** 5. **Web:** **66** passed, and tsc is clean.
- **Live (Docker and Ollama):**
  - ANOVA of `tenure_months` by `contract_type`: n = 200, **F = 1.33, p = 0.2659**, H0 not rejected at 5 %; group means 39.14, 35.63 and 42.83.
  - The onehot explanation was correct, including the limit that E2 ignores the encoding.
  - Preprocessing was recommended, validated, saved as `prep_5eacb6c6` and previewed (5 → 6 columns).
  - A component was created, its sandbox test passed, and the node was added as version `wfv_95dba478` of workflow "tiwtiwa".
- **Not tested live:** `create_model` (unit tests only), the Admin page and the Studio canvas in a browser.
- **Remaining limits:**
  - E2 can't train custom models, and nothing installs dependencies (they're listed for an admin to add).
  - Custom nodes receive only references, and the sandbox has no network.
  - The small model sometimes words things loosely (it once called tenure "la durée du bail").
- **Left from testing:** the component `custom_ref_prefix`, the extra version of workflow "tiwtiwa", and test conversations for `anova@emsi.ma` and `followup@emsi.ma`.

## Guidance and the demo page

- **Prompt sequences:** first 7 prompts, one per feature, then a 10-step sequence for "new Churn Prediction Pro": describe → ANOVA → chi-square → onehot → preprocessing → create workflow → standard_scale and validate → admin catalog → component → XGBoost model → run in the Studio and explain.
- **`docs/assistant-demo-new-churn.html`:** the session as a chat page, with stat cards, evidence chips and a section menu.
  - **4 answers in it are wrong:** a made-up `spec_123456`, an invented standard_scale refusal, a component added twice (n7 and n8), and the XGBoost step described as something it wasn't.
  - **Suggestions:** redo or remove those steps in the page; reject answers that mention IDs no tool returned; prevent duplicate nodes.

## Commits

See Phase 6: **`f3cde71`** (this work) and **`467723a`**.
