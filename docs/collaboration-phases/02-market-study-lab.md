# Phase 2 — Market study lab (Nov 29 to Dec 4, 2026)

Session: `a99b82dd`.

> **Source note:** the work between the approved plan and the first stop (stage 0 to the first short runs) and the plan details come partly from the **context summary** Claude wrote when the session ran out of context on Dec 1. Everything else comes from the transcript.

## Requests

1. "Read the codebase in `automl_projects/`."
2. "These projects are a market study (*étude de marché*): which libraries we can use and integrate, and what we can add. AutoML is said to be a black box. Explain briefly."
3. "Update the projects so I have more control, real training rather than hardcoded results, on my local CPU."
4. "continue"; then "yes, run both and use the GPU, qwen3.5:4b is already running."
5. "Make a script that tests everything and writes a log; read only the log, don't run the tests yourself."
6. "Make the fix, then give it to me to rerun"; then "check now."
7. "Yes, update the labels and write the script"; then "check."
8. "Write the script" (the comparison).

## 1. Analysis: a teaching demo, not a working AutoML platform

- None of the 7 libraries was installed. Most metrics, leaderboards, predictions and decision traces were hardcoded.
- Only **05 TPOT** (one ExtraTrees model, no genetic search) and **08 Agentic** (R² 0.9387, from its generated code) actually trained.
- **Problems found:**
  - Made-up results were labelled "success". `integration_hub.py` showed fallback metrics even when a run failed.
  - Project 08 wasn't really agentic: no LLM, no self-repair, and `exec()` with no sandbox.
  - The recommendation scoring was flawed.
  - 15 function names referenced in the docs don't exist.
  - Exports were stubs, and TPOT's `predict.py` evaluated on its own training rows.
- The port 8501 app (`automl_web_interface/app.py`) has its own separate scoring.

## 2. Short market-study explanation

- Every library follows the same steps: prepare → try models → score → choose or combine. They differ in how they search.
- **Recommendation:** integrate **FLAML** first, then **AutoGluon** as a high-accuracy option. Borrow ideas from PyCaret, TPOT and Auto-sklearn. Skip H2O (needs Java), Auto-sklearn (Linux only) and TabPFN (hard to explain) for now.
- **Your added value, "glass-box" AutoML:** a real decision trace, explanations backed by evidence (E3), user approval of the plan and budget, explained recommendations, and SHAP for the model itself.

## 3. Building a real local lab (plan approved)

**Decisions from the approved plan** *(from the context summary)*:

- One Docker container with one Python environment per library.
- Synthetic data plus your own CSV.
- Agentic mode: the LLM only plans in JSON and fixed code trains; **the LLM never writes or runs code**.
- The lab is separate from `ai-studio`: Compose project `automl-lab`, port `127.0.0.1:8600`, its own network.
- **Safety rules:**
  - Edit only `automl_projects/`.
  - No `prune`, `down -v`, `rmi` or `wsl --shutdown`.
  - Stop and ask if C: has less than 15 GB free.
  - No commits unless asked.
- Later change: build all the stages without stopping, and leave full testing for later.

**Built** (all under `automl_projects/`):

- `lab/`: `runner.py`, `jobs.py`, `data.py`, `frames.py`, `evaluate.py`, `predict.py`, `events.py`, `contracts.py`, `cli.py`, and `baseline/` (`adapter.py`, `controls.json`)
- One `adapter.py` and `controls.json` for each of `01_autogluon` to `08_agentic`; `08_agentic_automl_project/agent_system.py` rewritten
- `docker/Dockerfile`, `docker/envs/*`, `docker-compose.yml`, `server.py`, `static/lab.js`, `tests/short_run.py` and `.gitignore`
- Removed the made-up training, predictions and traces from the hub and dashboard. `verified_agentic_pipeline.py` was deleted (it's still in git history).
- A learning guide with 3 experiments added to each of the 8 manuals.

**Environments** *(from the context summary)*: Python 3.12 for most, 3.11 for PyCaret and 3.9 for Auto-sklearn; Java 17 for H2O. Versions: FLAML 2.8.0, AutoGluon 1.6.3, TPOT 1.1.0, H2O 3.46.0.9, PyCaret 3.3.2, TabPFN v2 weights, Auto-sklearn 0.15.0.

**Problems fixed during the build:**

- An XGBoost download timeout, fixed by switching to `xgboost-cpu`.
- The wrong Python version for H2O.
- Missing packages for TPOT and PyCaret.
- An image build that reported "exit 0" but had actually failed (the 0 came from the last command in the script).

**Short runs:** FLAML, AutoGluon, H2O, TPOT, PyCaret and TabPFN each completed one run. You then stopped the work.

**On "continue" (Dec 1):**

- TPOT's trace was fixed (2 generations, 16 pipelines).
- The dashboard was checked in Edge, and its misleading "LIVE" and "E1–E4" labels were corrected.
- Auto-sklearn's adapter and image were built.
- Auto mode blocked the Agentic run, so Claude asked for your approval.
- The 9 `ai-studio` containers had stopped on Nov 30 at 15:58 for an unknown reason. Claude didn't restart them.

**After "yes, run both":**

| | Agentic | Auto-sklearn |
|---|---|---|
| What ran | Qwen planned in 11.3 s, fully on the RTX 3070 | 27 trials in 61 s |
| Result | Random forest, R² 0.865 | Ensemble, ROC AUC 0.617, **F1 0** |

All 8 libraries then showed as "ready". **Decision:** the GPU is used only by the LLM. Training stays on the CPU, because the container has no GPU access.

## 4. `tests/full_test.py` (you run it, Claude reads only the log)

- **What it covers:** 32 runs (8 libraries × 3 CSV tasks plus their own dataset) with baselines; settings reaching the libraries; traces checked against raw files; reloaded models; bad input; cancel and timeout; Agentic privacy and GPU use; and a Docker and file safety check before and after.
- **Result (log `full_test_20261201_171328`):** 805 passed, 1 failed, 1 skipped. All 32 runs succeeded.
  - **Failure:** `KeyError: 'fold'` in PyCaret's `tuning.csv`. **Fix:** `04_pycaret_project/adapter.py` now always names the column `fold`. Rerunning with `--only 04_pycaret` gave `OVERALL: PASSED` (73 checks).
  - **Skip:** the `ai-studio` health check, because it wasn't running.
- **Weak scores noticed:** TPOT got AUC 0.554 on the binary task and 33% accuracy on the 3-class task; H2O got AUC 0.333 on its own dataset.

## 5. Labels and `tests/investigate.py`

- **Labels:** all 8 libraries are marked "tested" in `lab/contracts.py`, the manuals and the guides. "Tested" means the lab works with the library, not that its models are good.
- **Results (14 runs, 0 failures):**
  - **TPOT:** the search was too small. A tiny search scored AUC 0.554, a medium one 0.993 and a large one 0.994. With the tiny search, `VarianceThreshold` likely removed the important columns.
  - **H2O:** the test set had only 5 positive cases out of 60. The random forest scored 0.333 ± 0.11, while GLM scored 0.767 on the same data and 0.724 with 5,000 rows. Swapped classes are very unlikely.
- **Lessons for the study:** always compare against a baseline; looking inside helps find problems; small validation sets mislead model selection.

## 6. `tests/compare_all.py`

- 72 runs (8 libraries × 3 datasets × 3 seeds) plus 9 baselines, with 2,000 training and 500 test rows.
- Same splits for every library, a 120 s time setting and 2 threads. Settings were fixed before seeing any scores. It can be stopped and resumed.
- Only `--plan` was checked. **It has never been run.**

## Commits

- The lab was committed later as **`39ab70e`** "feat(automl-lab): shared lab runner with per-framework adapters" (Dec 4, Phase 4). `runs/` (342 MB) is excluded by its `.gitignore`.
- The Dec 4 merge and rebuild that also happened in this session are covered in Phase 6.
