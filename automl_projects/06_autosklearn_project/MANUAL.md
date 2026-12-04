# Auto-sklearn Project Manual: Meta-Learning & Bayesian Optimization

<!-- lab-guide -->
> **How to use this manual:** the **Understand it** section explains the real lab. The numbered sections
> after it are reference text from the original study. Their commands, speeds and scores **weren't
> measured in this lab**, and some describe older scripts. Use the dashboard (http://localhost:8600)
> or `python train.py --settings` instead.
>
> **Testing status:** **tested** with `tests/full_test.py`. This means the lab works with this library. It doesn't mean its models are good.

## Understand it

### How it works
1. **Meta-learning** suggests starting points that worked on similar datasets.
2. **SMAC** (Bayesian optimization) uses past results to choose the next pipelines.
3. After the search, **ensemble selection** can combine several evaluated pipelines.

### What you can see
Trial results, the leaderboard, run statistics and ensemble weights, when Auto-sklearn provides them.

### What you can't see
A simple reason for each choice. SMAC uses another model to predict which settings are worth trying.

### 3 experiments
Use the **same split** for all the runs in an experiment, and change **one setting at a time**. The questions
below don't have a guaranteed answer. Repeat each experiment with other seeds where possible, because small
differences can be due to chance.

| # | Change | Look at | Question |
|---|---|---|---|
| 1 | `metalearning_starts` 0, then 25 | First trials and their scores | Do past results help the search start well? |
| 2 | `ensemble_size` 1, then 20 | Ensemble weights and test score | Does combining pipelines help? |
| 3 | `time_limit_s` 60, then 300 | Number of successful trials | Does more time improve the result? |

---

## 1. Overview & Paradigm
**Auto-sklearn** is the pioneering automated machine learning toolkit built on top of `scikit-learn`.

### Key Characteristics:
- **Meta-Learning Warm Start (OpenML)**: Computes meta-features of the input dataset (number of samples, feature skewness, dimensionality, entropy) and initializes the search with algorithm configurations that succeeded on similar OpenML datasets.
- **Bayesian Optimization via SMAC3**: Uses Sequential Model-based Algorithm Configuration (Random Forest surrogate models) to navigate hyperparameters and data preprocessing steps.
- **Post-Hoc Ensemble Building**: Constructs an ensemble of the best models identified during optimization using ensemble selection.

---

## 2. Prerequisites & Environment
- **Operating Systems**: **Linux only** (Ubuntu, Debian, CentOS).
  - *Windows / macOS Requirement*: Must run via **Docker** or **WSL2** (Windows Subsystem for Linux).
- **Python Version**: 3.8 to 3.10.
- **System Unix Packages**:
  - `swig`
  - `build-essential` (C++11 compiler: `gcc`, `g++`)
  - `python3-dev`

---

## 3. Installation

### Method A: Docker (Recommended on Windows/macOS)
Build and run the provided container:
```bash
docker build -t autosklearn-project .
docker run --rm -v ${PWD}:/app autosklearn-project
```

### Method B: Native Linux / WSL2
```bash
sudo apt-get update && sudo apt-get install -y swig build-essential python3-dev
pip install auto-sklearn
pip install -r requirements.txt
```

---

## 4. Project Structure
```
06_autosklearn_project/
├── Dockerfile             # Multi-stage Linux container with SWIG & C++11 toolchain
├── requirements.txt       # Dependencies (auto-sklearn, scikit-learn, pandas, joblib)
├── dataset.py             # Generates bank marketing term deposit dataset
├── train.py               # Runs SMAC3 Bayesian search + OpenML meta-learning
├── predict.py             # Loads pickled ensemble and runs batch scoring
└── MANUAL.md              # Complete operating manual
```

---

## 5. Step-by-Step Usage Guide

### Step 1: Generate Dataset
```bash
python dataset.py
```
Creates `bank_marketing.csv` simulating telemarketing campaigns (call durations, account balances, loan status, campaign frequency, and deposit conversions).

### Step 2: Run Meta-Learning & Bayesian Optimization
```bash
# Via Python (Linux/WSL) or Docker
python train.py
```
- Extracts dataset meta-features and warm-starts using the top 15 OpenML configurations.
- Executes Bayesian optimization rounds via SMAC3.
- Builds an ensemble of models and saves `autosklearn_model.pkl`.

### Step 3: Run Production Scoring
```bash
python predict.py
```
Loads `autosklearn_model.pkl` and predicts conversion probability on incoming leads.

---

## 6. Production Deployment Summary
| Attribute | Specification |
|---|---|
| **Serialization Formats** | Standard Scikit-learn Pipeline via Pickle / Joblib |
| **Inference Latency** | 10 - 50 ms |
| **Python Dependency** | Yes (Linux-compatible Python environment) |
| **Ideal Use Case** | Academic research, benchmarks against standard scikit-learn baselines, Linux-based serverless or batch jobs |
