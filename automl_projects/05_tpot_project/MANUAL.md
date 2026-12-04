# TPOT Project Manual: Genetic Programming Pipeline Optimization

<!-- lab-guide -->
> **How to use this manual:** the **Understand it** section explains the real lab. The numbered sections
> after it are reference text from the original study. Their commands, speeds and scores **weren't
> measured in this lab**, and some describe older scripts. Use the dashboard (http://localhost:8600)
> or `python train.py --settings` instead.
>
> **Testing status:** **tested** with `tests/full_test.py`. This means the lab works with this library. It doesn't mean its models are good.

## Understand it

### How it works
1. TPOT creates a **population** of pipelines, each combining data preparation and a model.
2. Each pipeline gets a cross-validation score.
3. Good pipelines become parents. **Mutation** changes one pipeline, and **crossover** combines two.
4. This repeats over several **generations**. One pipeline is kept at the end and trained on all the training rows.

### What you can see
Evaluated pipelines, their scores and generations, parent information when TPOT provides it, and the readable final pipeline.

### What you can't see
Why a particular change worked. The search is random, so a score doesn't explain the cause.

### 3 experiments
Use the **same split** for all the runs in an experiment, and change **one setting at a time**. The questions
below don't have a guaranteed answer. Repeat each experiment with other seeds where possible, because small
differences can be due to chance.

| # | Change | Look at | Question |
|---|---|---|---|
| 1 | `generations` 1, then 5 | Best score in each generation | Do later generations still improve? |
| 2 | `population_size` 5, then 20, with the same number of generations | Variety of pipelines and training time | Does a larger population find better pipelines? |
| 3 | Seeds 1, 2 and 3, with the same settings | Final pipelines and test scores | How much does the result depend on chance? |

---

## 1. Overview & Paradigm
**TPOT** (Tree-based Pipeline Optimization Tool) uses **Genetic Programming** (powered by the DEAP library) to explore and construct end-to-end scikit-learn machine learning pipelines.

### Key Characteristics:
- **Evolutionary Pipeline Search**: Generates dynamic tree pipelines combining data cleaners, feature selectors (RFE, VarianceThreshold), transformers (PCA, Scalers), and estimators.
- **Genetic Operations**: Performs mutations, crossover, and fitness evaluations across generations of pipelines.
- **Audit-Ready Native Python Export**: Instead of saving a proprietary binary format, TPOT exports a **pure, readable Python script (`.py`)** containing standard `scikit-learn` code. The deployed model requires **ZERO TPOT runtime dependency**!

---

## 2. Prerequisites & Environment
- **Operating Systems**: Windows, Linux, macOS.
- **Python Version**: 3.10 to 3.13.
- **Core Dependencies**: `tpot`, `deap`, `scikit-learn`, `numpy`, `scipy`.

---

## 3. Installation
Install TPOT:

```bash
pip install tpot
```

Or install local project dependencies:
```bash
pip install -r requirements.txt
```

---

## 4. Project Structure
```
05_tpot_project/
├── requirements.txt           # Dependencies (tpot, scikit-learn, pandas, deap)
├── dataset.py                 # Generates cybersecurity network intrusion dataset
├── train.py                   # Runs genetic search and exports clean native Python code
├── tpot_exported_pipeline.py  # Generated pure scikit-learn script (Zero TPOT dependency)
├── predict.py                 # Evaluates and serves the exported native scikit-learn pipeline
└── MANUAL.md                  # Complete operating manual
```

---

## 5. Step-by-Step Usage Guide

### Step 1: Generate Dataset
```bash
python dataset.py
```
Outputs `network_traffic.csv` containing network traffic attributes (packet duration, protocols, failed logins, transfer sizes, anomaly labels).

### Step 2: Run Genetic Optimization
```bash
python train.py
```
- Evolves pipeline trees over `generations=3` with `population_size=15`.
- Evaluates pipelines using cross-validated ROC-AUC.
- Generates `tpot_exported_pipeline.py` containing the winning scikit-learn pipeline.

### Step 3: Serve the Audited Code in Production
```bash
python predict.py
```
- Imports the exported scikit-learn components (`make_pipeline`, `RobustScaler`, `ExtraTreesClassifier`).
- Executes fast scoring (5 - 20 ms latency) without requiring TPOT to be installed in the serving container.

---

## 6. Production Deployment Summary
| Attribute | Specification |
|---|---|
| **Serialization Formats** | **Native Python Source Code (`.py`)** |
| **Inference Latency** | 5 - 20 ms |
| **Python Dependency** | Yes (standard `scikit-learn` only; **zero** TPOT dependency) |
| **Ideal Use Case** | Highly regulated sectors (banking, healthcare, defense) requiring code auditing, legal compliance, and transparent source reviews |
