# Master AutoML Architecture & Project Integration Guide

> **Based on:** `Guide_Complet_Intégration_AutoML.pdf`  
> **Workspace Location:** `D:\EMSI\5emme\AUTOML\automl_projects\`

---

## AutoML lab: start here

This folder is a **market study** that shows how 8 AutoML approaches work. The lab runs **real CPU training**
and builds its trace from real logs, API results and measurements. It's separate from the main project.

```bash
cd automl_projects
docker compose up -d --build     # then open http://localhost:8600
docker compose stop              # stops only the lab
```

Steps: **Data → Configure → Run → Inspect → Compare**. Each trace event has a source label:

| Label | Meaning |
|---|---|
| `library` | Comes from the library's own logs or API |
| `measured` | Measured by our lab |
| `derived` | Worked out using the rule shown with the event |

**Rules**
- Training and tuning only use the training rows. The test rows stay locked until training has finished.
- Failed, cancelled or timed-out runs never show scores.
- Only runs on the same split can be compared. Small differences may be due to chance, so one dataset
  can't show which library is best.
- If the library doesn't give a reason, the lab doesn't make one up.

**Testing status:** all 8 libraries are marked **tested** because they passed `tests/full_test.py`.
This means the lab works with them, not that their models are good. The dashboard shows the current status and
explains why a library isn't available.

**Change how a library works:** edit `adapter.py` (training and trace) or `controls.json` (settings) in its
folder. These changes apply to the next run. To change package versions, edit the files in `docker/envs/`
and rebuild the image.

**Command line:** in a project folder, run `python train.py --settings` to see the settings. For example:
`python train.py --rows 500 --set seed=1`.

---

## 1. Project catalogue (reference)

The next three sections come from the original study. Their speeds and rankings are **reference values
that we haven't measured**. The table lists 8 study projects. They aren't production-ready.

| Project Folder | Technology / Framework | Paradigm | Key Differentiator | Manual Link |
|---|---|---|---|---|
| **`01_autogluon_project`** | **AutoGluon** (AWS) | Multi-layer Stacking & Ensembling | Bagging, stacking and weighted ensembles | [Manual](file:///D:/EMSI/5emme/AUTOML/automl_projects/01_autogluon_project/MANUAL.md) |
| **`02_flaml_project`** | **FLAML** (Microsoft) | Budget Search (BlendSearch) | Resource-frugal, strict time budgets | [Manual](file:///D:/EMSI/5emme/AUTOML/automl_projects/02_flaml_project/MANUAL.md) |
| **`03_h2o_automl_project`** | **H2O AutoML** (H2O.ai) | Distributed In-Memory (JVM) | Ultra-fast MOJO binaries (< 1 ms latency) | [Manual](file:///D:/EMSI/5emme/AUTOML/automl_projects/03_h2o_automl_project/MANUAL.md) |
| **`04_pycaret_project`** | **PyCaret** | Low-Code OOP MLOps Wrapper | Rapid experimentation & MLflow pipelines | [Manual](file:///D:/EMSI/5emme/AUTOML/automl_projects/04_pycaret_project/MANUAL.md) |
| **`05_tpot_project`** | **TPOT** (DEAP) | Genetic Programming Trees | Evolves pipelines; the final one is readable | [Manual](file:///D:/EMSI/5emme/AUTOML/automl_projects/05_tpot_project/MANUAL.md) |
| **`06_autosklearn_project`** | **Auto-sklearn** | Meta-Learning + Bayesian (SMAC3) | OpenML warm-start & Linux/Docker execution | [Manual](file:///D:/EMSI/5emme/AUTOML/automl_projects/06_autosklearn_project/MANUAL.md) |
| **`07_tabpfn_project`** | **TabPFN** | Tabular Foundation Model (In-Context) | No model search; training rows become the model's context | [Manual](file:///D:/EMSI/5emme/AUTOML/automl_projects/07_tabpfn_project/MANUAL.md) |
| **`08_agentic_automl_project`** | **Agentic AutoML** | Multi-Agent LLM Orchestration | LLM proposes a JSON plan; fixed code checks it and trains | [Manual](file:///D:/EMSI/5emme/AUTOML/automl_projects/08_agentic_automl_project/MANUAL.md) |

---

## 2. Deployment and latency (reference values, not measured here)

| Framework | Serialization Format | Inference Latency | Non-Python Runtime? | Recommended Deployment Target |
|---|---|---|---|---|
| **H2O AutoML** | Binary MOJO / POJO | **< 1 ms** | **Yes** (Pure Java, C++, R, Scala) | High-frequency trading, banking microservices |
| **AutoGluon** | ONNX Graph / PyTorch | **1 - 5 ms** (ONNX) | **Yes** (C++, Go via ONNX Runtime) | Low-latency containerized C++/Go microservices |
| **TPOT** | Native Python script (`.py`) | **5 - 20 ms** | No (Standard `scikit-learn`) | Regulated industries requiring code auditing |
| **PyCaret** | Scikit-learn Pipeline (`.pkl`) | **10 - 50 ms** | No (Python required) | Standard Web APIs (FastAPI, Flask, Docker) |
| **FLAML** | Pickle / Joblib | **10 - 20 ms** | No (Python required) | Edge devices, resource-capped serverless |
| **Auto-sklearn** | Scikit-learn Pickle (`.pkl`) | **10 - 50 ms** | No (Linux Python required) | Batch offline processing, Linux environments |
| **TabPFN** | PyTorch Transformer Weights | **5 - 80 ms** | No (PyTorch / GPU runtime) | Small-batch zero-shot clinical/scientific APIs |
| **Agentic AutoML**| Scikit-learn pipeline (joblib) | Not measured | No (Python required) | Study of plans that users can review |

---

## 3. Decision tree (simple rules, not test results)

```mermaid
flowchart TD
    Start["New AutoML Project Requirement"] --> Q1{"Is maximum predictive accuracy the #1 priority?"}
    Q1 -- Yes --> AG["AutoGluon (presets='best_quality')"]
    Q1 -- No --> Q2{"Does the target system require <1ms non-Python deployment?"}
    
    Q2 -- Yes --> H2O["H2O AutoML (Export to MOJO/POJO)"]
    Q2 -- No --> Q3{"Are computational resources or search time heavily limited?"}
    
    Q3 -- Yes --> FLAML["FLAML (BlendSearch with strict time_budget)"]
    Q3 -- No --> Q4{"Does compliance/law require inspectable, auditable source code?"}
    
    Q4 -- Yes --> TPOT["TPOT (Export to pure Python scikit-learn .py)"]
    Q4 -- No --> Q5{"Is the dataset small, and do you want to avoid a model search?"}
    
    Q5 -- Yes --> TABPFN["TabPFN (In-Context Foundation Model)"]
    Q5 -- No --> Q6{"Do you need rapid low-code prototyping with MLflow & SHAP?"}
    
    Q6 -- Yes --> PYCARET["PyCaret (OOP Classification/Regression)"]
    Q6 -- No --> AGENTIC["Agentic AutoML (LLM plans, fixed code trains)"]
```

---

## 4. Learning path

1. Run FLAML on its synthetic dataset. Check that the baseline has finished too.
2. Open **Inspect** and find the trial FLAML chose in its raw log.
3. Compare permutation importance with the columns used in the synthetic formula.
4. Do the 3 experiments in each project's `MANUAL.md`. Change one setting at a time and use the same split.
5. Try your own CSV. Check for ID columns, and for columns that wouldn't be known when making a real prediction.

---

## 5. Official References & Documentation
- **AutoGluon**: [https://auto.gluon.ai/](https://auto.gluon.ai/)
- **FLAML**: [https://microsoft.github.io/FLAML/](https://microsoft.github.io/FLAML/)
- **H2O AutoML**: [https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html)
- **PyCaret**: [https://pycaret.org/](https://pycaret.org/)
- **TPOT**: [https://epistasislab.github.io/tpot/](https://epistasislab.github.io/tpot/)
- **Auto-sklearn**: [https://automl.github.io/auto-sklearn/](https://automl.github.io/auto-sklearn/)
- **TabPFN**: [https://github.com/automl/TabPFN](https://github.com/automl/TabPFN)
- **TabArena Benchmark**: [https://github.com/automl/TabArena](https://github.com/automl/TabArena)
