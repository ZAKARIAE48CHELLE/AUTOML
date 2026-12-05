# TabPFN Project Manual: Tabular Foundation Models & In-Context Learning

<!-- lab-guide -->
> **How to use this manual:** the **Understand it** section explains the real lab. The numbered sections
> after it are reference text from the original study. Their commands, speeds and scores **weren't
> measured in this lab**, and some describe older scripts. Use the dashboard (http://localhost:8600)
> or `python train.py --settings` instead.
>
> **Testing status:** **tested** with `tests/full_test.py`. This means the lab works with this library. It doesn't mean its models are good.

## Understand it

### How it works
1. TabPFN is a transformer that was **already trained** on many synthetic datasets.
2. `fit` prepares your training rows as **context**. It doesn't update the model's weights.
3. To predict, the model reads the context and new rows together.
4. Several slightly different versions (estimators) can be averaged. **There is no model search.**

### What you can see
The model version, context size, timings, and validation scores for different context sizes.

### What you can't see
Why the network made a prediction. Permutation importance and what-if test how it responds to changes, but don't show its internal reasoning.

### 3 experiments
Use the **same split** for all the runs in an experiment, and change **one setting at a time**. The questions
below don't have a guaranteed answer. Repeat each experiment with other seeds where possible, because small
differences can be due to chance.

| # | Change | Look at | Question |
|---|---|---|---|
| 1 | `context_rows` 100, then 500 | Test score and prediction time | How much do extra context rows help? |
| 2 | `n_estimators` 1, then 4 | Test score and prediction time | Is averaging several versions worth the extra time? |
| 3 | Compare TabPFN with the baseline on 100 rows, then on 800 | Test scores | On this dataset, at which size does TabPFN help most? |

---

## 1. Overview & Paradigm
**TabPFN** (Prior-Data Fitted Networks) represents the 2025/2026 paradigm shift in AutoML: **Tabular Foundation Models (In-Context Learning)**.

### Traditional AutoML vs TabPFN:
- **Traditional AutoML (CASH)**: Runs hundreds of iterative training rounds testing Random Forests, LightGBM, and Neural Nets, optimizing hyperparameters on the specific dataset. Requires minutes to hours.
- **TabPFN (Foundation Model)**: A large Transformer architecture pre-trained on millions of synthetic tabular datasets with varied causal structures, noise distributions, and priors.
- **Zero Training Time (0 seconds)**: The training dataset `(X_train, y_train)` is passed directly into the Transformer's attention context window in a single forward pass.

---

## 2. Prerequisites & Technical Specifications
- **Operating Systems**: Windows, Linux, macOS.
- **Python Version**: 3.10 to 3.13.
- **Hardware & VRAM**:
  - CPU: Runs out-of-the-box for small datasets (< 1,000 samples).
  - GPU: Strongly recommended for datasets with > 1,000 samples (requiring 16 GB to 32 GB+ VRAM for large context attention matrices).
- **Scope Limitations**:
  - Best suited for datasets up to ~10,000 samples and ~100 features.
  - Exclusively for tabular classification/regression tasks.

---

## 3. Installation
Install TabPFN and PyTorch:

```bash
pip install tabpfn torch
```

Or install local project dependencies:
```bash
pip install -r requirements.txt
```

---

## 4. Project Structure
```
07_tabpfn_project/
├── requirements.txt       # Dependencies (tabpfn, torch, scikit-learn, pandas)
├── dataset.py             # Generates complex non-linear biomarker drug response dataset
├── train_and_infer.py     # Measures 0-second fit time & demonstrates In-Context forward pass
└── MANUAL.md              # Complete operating manual
```

---

## 5. Step-by-Step Usage Guide

### Step 1: Generate Dataset
```bash
python dataset.py
```
Generates `biomarker_drug_response.csv` with 10 continuous genetic expression indicators exhibiting complex non-linear cross-feature interactions.

### Step 2: Run Zero-Shot In-Context Learning
```bash
python train_and_infer.py
```
- Instantiates pre-trained `TabPFNClassifier`.
- Feeds `X_train` and `y_train` into the Transformer context in **0.00 seconds** of gradient updates.
- Executes single-pass attention inference on the test set.
- Outputs ROC-AUC, classification accuracy, and per-sample latency.

---

## 6. Production Deployment Summary
| Attribute | Specification |
|---|---|
| **Paradigm** | In-Context Learning (Transformer Prior-Data Fitted Network) |
| **Training Time** | **0 seconds (Instant zero-shot)** |
| **Inference Latency** | 20 - 80 ms per batch (CPU) / 5 - 15 ms (GPU) |
| **VRAM Consumption** | Scales with context window (24 - 32 GB for large datasets) |
| **Ideal Use Case** | Small-to-medium clinical data, rapid zero-shot predictions, active learning, Bayesian cold-start |
