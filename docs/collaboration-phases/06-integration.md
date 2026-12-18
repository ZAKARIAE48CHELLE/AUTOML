# Phase 6 — Integration and wrap-up (Dec 4 to 18, 2026)

Sources: sessions `a99b82dd` (Dec 4, end), `f1e6f0e5` (Dec 8), `404a0f1c` (Dec 8, end) and the current session (Dec 18), all from transcripts. Session `6736a4c3` (Dec 16) had no content: every reply was a network error.

## 1. Second courtish merge and rebuild (Dec 4)

- **Request:** "remerge the courtish branch with me and main"; then "check everything"; then "do the req".
- Merge commit **`16e68ab`** brought in courtish's admin section shared by E1 to E4 (46 files): `admin-service`, `sandbox-runner`, gateway routes, the E4 admin catalog and `tests/test_admin.py`.
- Your 76 uncommitted changes were stashed and restored. `apps/web/package.json` and `package-lock.json` combined your `react-markdown`/`remark-gfm` with courtish's `katex`/`@types/katex`.
- `main` was fast-forwarded and pushed; it also picked up `e91f578`.
- **Check:** 57 Python tests, plus the web typecheck, 59 tests and build, all passed. `npm install` added katex.
- The running containers had old code, and C: had only 15.9 GB free, so Claude stopped at the 15 GB rule and asked.
- **You chose option 2:** `docker builder prune` freed 17 GB without touching images, containers or volumes. The first rebuild failed on a Docker Hub network error; the second worked.
- **Result:** 11 services up, 6 of 6 health routes OK through the gateway, `/admin/catalog` working, the secret route blocked from outside, the volume `ai_studio_postgres_data` kept, and the lab untouched.
- **Left open:** C: at 14.3 GB free; `ADMIN_SECRET_KEY` and `ADMIN_SERVICE_TOKEN` missing from `.env`.

## 2. Merging all branches (Dec 8, session `f1e6f0e5`)

- **Requests:** "resume the convo" (not possible, no context carried over), "merge all the branches with me", "I mean get the changes on courtish into mine", "when?".
- `git merge origin/courtish` **fast-forwarded by 13 commits**:
  - E1 auth and real split partitions (`70c0c02`)
  - E2 metrics, inference and deep learning (CPU torch)
  - E3 proposals and E4 admin fixes (`0df8e58`)
  - `tools/e1-workbench`

  `yasmine` and `ZaidHarboul25_pull_Branch` were already included. The branch ended at **`0df8e58`**.
- **"Rebuild the containers if needed":** everything was rebuilt (E1 to E4, sandbox, gateway, and E2's Dockerfile for torch) and came up healthy.
- **"Push":** "Everything up-to-date"; `origin/zakariae` was already at `0df8e58`.

## 3. The `DATA_NOT_STORED` training failure

- **Symptom:** training nodes n4 and n5 failed with `TRAINING_FAILED … /splits/split_f4c0787c/data?part=train : 409 DATA_NOT_STORED`, and compare node n6 was skipped.
- **Diagnosis:** not a bug. Since `70c0c02`, training reads the actual rows from the CSV that E1 saved at import (now raised at `services/e1-data-service/app/main.py:823`). Your dataset was imported before that change, so its file was never stored. Files live on the named volume `e1_data` and survive rebuilds.
- **Fix:** re-import the CSV, re-run the split, then run the workflow again.

## 4. RowActions on 7 tables

- **Request:** "for each table add an action section where we can update or delete an instance."
- **Backend:** new update and delete endpoints in E1 (dataset rename and delete, split delete that checks E2 for runs first), E2 (runs, with `RunUpdateRequest`; jobs) and E4 (workflows, executions, registry).
- **Frontend:** a shared `apps/web/src/components/RowActions.tsx` (edit and delete, each with a confirmation dialog that shows the server's reason for a refusal).

| Table | Edit | Delete |
|---|---|---|
| Datasets | Rename | Removes its versions, specs and stored file; refused while splits use it |
| Splits | — | Refused while training runs used it |
| Recent training jobs | — | Once finished; Cancel while running |
| Experiments (runs) | Rename | Removes its model file; refused while a registry version uses it |
| Workflows | Rename | Removes its versions and approvals; refused while executions exist |
| Executions | — | Once finished; Cancel while running |
| Model registry | Back to "candidate" | Refused while in production |

- **Decisions:**
  - Splits can't be edited; you create a new one instead.
  - Registry edits only demote; promotion still requires approval.
  - Deletes are blocked while something depends on the row, rather than deleting everything along with it.
- **Tests:** tsc was clean, and E1, E2, E4 and web were rebuilt and healthy. Only IDs that don't exist were tested (204 for delete, 404 for rename). A real delete was blocked by the permission system, so real deletes and refusal messages are untested. Mock mode doesn't support these routes.
- **"Rebuild the front container":** done.
- **"The dialog is cut off by the table":** the dialogs are now drawn over the whole page with a React portal to `document.body`. Rebuilt, but not checked in a browser.

## 5. Commits and `stop.ps1` (Dec 8, end of session `404a0f1c`)

- **Before committing:** E3 100, E1 5 and web 66 tests passed, and tsc was clean.
- **`f3cde71`** feat(e3,e1): assistant preprocessing, admin catalog and statistical tests (Phase 5, plus the HTML demo).
- **`467723a`** chore: the changes still pending from section 4 (RowActions, list pages, E1/E2/E4 and compose edits). Committed because you said "everything", without a separate review.
- `main` fast-forwarded to `467723a`.
- **VmmemWSL:** it's the WSL2 virtual machine behind Docker Desktop. Claude suggested `.wslconfig` limits and Resource Saver.
- **`stop.ps1`:** stops the containers (keeping data), quits Docker Desktop and runs `wsl --shutdown`. Options: `-KeepDocker`, `-KeepWsl`, `-Down`. Claude ran it at your request: 13 containers stopped and VmmemWSL gone.
- **`a270d9c`** chore: add stop.ps1. `zakariae` and `main` both point to it.

## 6. Branch check (Dec 18, current session)

- **Request:** fetch all branches, merge anything new into `zakariae` (asking about uncertain conflicts), run the tests, report on the open items, don't push.
- **Result:** `git fetch --all --prune` found **0 new commits** on `courtish` (Dec 6), `yasmine` (Dec 5), `main`, `ZaidHarboul25_pull_Branch` (Dec 4) or `origin/zakariae`. Nothing was merged.
- **Open items:**
  - **`job_id`/`id` mismatch: fixed.** `adapters.py:115` reads `r.get("job_id") or r["id"]`; this came from Yasmine's commit "fix E4 adapter job_id fallback".
  - **Missing project ID: fixed in code.** `executor.py:164` builds the context with `project_id`, task and target, and `adapters.py:112` forwards them to E2. Not verified end to end.
  - **`DATA_NOT_STORED`:** unchanged and by design; re-import the dataset.
- **Tests, each suite run on its own:** web 66/66, `tests/` 81/81, E3 100/100, E1 5/5.
  - Running all services in one pytest command gives 24 false failures and 1 error, because every service's code package is named `app`.
  - Running pytest from the repo root also collects `tools/e1-workbench` files that aren't real tests.
  - E2 and E4 have no `tests/` folder of their own; they're covered by `tests/`.
