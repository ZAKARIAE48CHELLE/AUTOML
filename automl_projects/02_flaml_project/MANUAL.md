# FLAML Project Manual: Fast & Lightweight AutoML (Microsoft Research)

<!-- lab-guide -->
> **How to use this manual:** the **Understand it** section explains the real lab. The numbered sections
> after it are reference text from the original study. Their commands, speeds and scores **weren't
> measured in this lab**, and some describe older scripts. Use the dashboard (http://localhost:8600)
> or `python train.py --settings` instead.
>
> **Testing status:** **tested** with `tests/full_test.py`. This means the lab works with this library. It doesn't mean its models are good.

## Understand it

### How it works
1. FLAML starts with **cheap settings**, such as small models.
2. It shares the time between model types based on their results and training cost so far.
3. **CFO** searches near good settings. **BlendSearch** combines this with global search. **Random search** picks settings at random.
4. The trial with the lowest validation loss wins. Optional stacking can combine the best models.

### What you can see
Every trial recorded in FLAML's log: the model, settings, validation loss, time and number of training rows. You can also see FLAML's chosen trial, and the models it never tried.

### What you can't see
Why FLAML chose the next settings, and the score for each cross-validation fold.

### 3 experiments
Use the **same split** for all the runs in an experiment, and change **one setting at a time**. The questions
below don't have a guaranteed answer. Repeat each experiment with other seeds where possible, because small
differences can be due to chance.

| # | Change | Look at | Question |
|---|---|---|---|
| 1 | `time_limit_s` 10, then 60 | Number of trials and best validation loss | When do extra trials stop helping? |
| 2 | Allow only `lgbm`, then all the default models | Trials for each model | Is it better to focus on one model or try several? |
| 3 | With the same `max_trials`: `search_method` `cfo`, then `random` | How the best loss changes over time | Does CFO find a better result in the same number of trials? Make sure both runs reach the trial limit. |

---

## 1. Overview & Paradigm
**FLAML** (Fast and Lightweight AutoML) is developed by Microsoft Research. It is engineered for scenarios where computational resources, memory, or execution time are strictly capped.

### Key Characteristics:
- **BlendSearch Algorithm**: Combines global exploration (Bayesian optimization) with rapid local exploitation (cost-frugal search). It tests small, fast models first before scaling to heavier models.
- **Budget-Aware Optimization**: Explicitly takes a `time_budget` parameter (e.g. 30s, 60s, 300s) and guarantees the best possible model within that timeframe.
- **Low Memory Footprint**: Runs seamlessly on single-core laptops or resource-constrained container instances.
- **Distributed Scaling**: Optional cluster parallelization via Ray or Apache Spark.

---

## 2. Prerequisites & Environment
- **Operating Systems**: Windows, Linux, macOS.
- **Python Version**: 3.10 to 3.13.
- **Distributed Computing (Optional)**: Ray (`pip install ray`) or Apache Spark (`pip install pyspark`).

---

## 3. Installation
Install FLAML in your environment:

```bash
# Standard installation
pip install flaml[automl]

# With Ray / Spark distributed support:
pip install flaml[automl,ray,spark]
```

Or install using the local project requirements:
```bash
pip install -r requirements.txt
```

---

## 4. Project Structure
```
02_flaml_project/
├── requirements.txt       # Dependencies (flaml, scikit-learn, pandas, joblib)
├── dataset.py             # Generates realistic loan default dataset
├── train.py               # Runs budget-constrained BlendSearch and exports model
├── predict.py             # Loads trained model and scores loan applicants
└── MANUAL.md              # Complete operating manual
```

---

## 5. Step-by-Step Usage Guide

### Step 1: Generate Dataset
```bash
python dataset.py
```
Outputs `loan_default_data.csv` with synthetic loan applicants detailing credit score, debt-to-income ratio, annual income, home ownership, and loan intent.

### Step 2: Run FLAML Training Under Budget
```bash
python train.py
```
- Sets a strict `time_budget=30` (30 seconds).
- Explores LightGBM (`lgbm`), Random Forest (`rf`), XGBoost, Extra Trees, and CatBoost.
- Logs search steps to `flaml_search.log`.
- Outputs the winning estimator, optimal hyperparameters, and test ROC-AUC.
- Persists model artifact to `flaml_best_model.pkl`.

### Step 3: Run Fast Inference
```bash
python predict.py
```
Loads `flaml_best_model.pkl` and predicts approval status and default risk on incoming applications with sub-10ms response time.

---

## 6. Production Deployment Summary
| Attribute | Specification |
|---|---|
| **Serialization Formats** | Python Pickle / Joblib / MLflow Model Registry |
| **Inference Latency** | 10 - 20 ms |
| **Python Dependency** | Yes (Python + standard scikit-learn/LightGBM dependencies) |
| **Ideal Use Case** | Severely constrained CPU/RAM budgets, edge containers, fast prototyping, real-time AutoML retraining pipelines |
