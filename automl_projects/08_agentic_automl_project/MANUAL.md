# Agentic AutoML Project Manual: Multi-Agent LLM Orchestration

<!-- lab-guide -->
> **How to use this manual:** the **Understand it** section explains the real lab. The numbered sections
> after it are reference text from the original study. Their commands, speeds and scores **weren't
> measured in this lab**, and some describe older scripts. Use the dashboard (http://localhost:8600)
> or `python train.py --settings` instead.
>
> **Testing status:** **tested** with `tests/full_test.py`. This means the lab works with this library. It doesn't mean its models are good.

## Understand it

### How it works
1. A local LLM gets **summary statistics** about the columns, but no rows of data.
2. It returns a **JSON plan** with models, settings and reasons.
3. Fixed code rejects anything outside the allowed list. The LLM can try to fix an invalid plan up to twice.
4. Fixed code cross-validates the models and sends the **validation** scores back for the next round.
5. Fixed code, **not the LLM**, chooses the best score. The LLM never sees test scores and never writes or runs code.

### What you can see
Every prompt, reply, repair and plan, plus each trial's cross-validation score and any error.

### What you can't see
Whether the LLM's reason is the real cause of its choice. Its reasons can sound right but still be wrong.

### 3 experiments
Use the **same split** for all the runs in an experiment, and change **one setting at a time**. The questions
below don't have a guaranteed answer. Repeat each experiment with other seeds where possible, because small
differences can be due to chance.

| # | Change | Look at | Question |
|---|---|---|---|
| 1 | `rounds` 1, then 3 | Best cross-validation score in each round | Does the LLM use the feedback well? |
| 2 | Allow only `random_forest`, then all the default models | Plans and scores | Does more choice lead to better plans? |
| 3 | Compare with FLAML on the same split | Number of trials, total time and test score | Does the LLM do better than a normal search, or does it mainly add readable plans? |

---

## 1. Overview & Paradigm
**Agentic AutoML** represents the convergence of Large Language Models (LLMs), autonomous multi-agent frameworks (e.g. Microsoft AutoGen, LangGraph, MLZero), and Machine Learning automation.

Instead of running black-box combinatorial parameter searches:
- Specialized AI agents collaborate in natural language and code.
- **Architect Agent**: Inspects business context, column distributions, and recommends pipeline architectures (e.g. feature scalers, categorical encoders, model family).
- **Coder Agent**: Writes production-grade Python/PyTorch/scikit-learn pipeline code following software engineering best practices.
- **Reviewer Agent**: Intercepts script execution in a sandbox, traps runtime errors, stack traces, and data mismatches, and sends structured diagnostics back to the Coder agent for instant self-healing.

---

## 2. Prerequisites & Environment
- **Operating Systems**: Windows, Linux, macOS.
- **Python Version**: 3.10 to 3.13.
- **Core Dependencies**: `pandas`, `numpy`, `scikit-learn`, `joblib`.
- **LLM Integrations (Optional)**: Compatible with local or cloud LLM backends (OpenAI API, Anthropic Claude, Google Gemini, Ollama) via AutoGen or custom agent harnesses.

---

## 3. Installation
Install project dependencies:

```bash
pip install -r requirements.txt
```

---

## 4. Project Structure
```
08_agentic_automl_project/
├── requirements.txt              # Standard Python scientific stack
├── dataset.py                    # Generates customer lifetime value (CLV) dataset
├── agent_system.py               # Implements Architect, Coder, and Reviewer agents
├── run_agentic_pipeline.py       # Orchestrates the autonomous multi-agent execution loop
├── verified_agentic_pipeline.py  # Production-ready code produced and verified by agents
└── MANUAL.md                     # Complete operating manual
```

---

## 5. Step-by-Step Usage Guide

### Step 1: Generate Dataset
```bash
python dataset.py
```
Generates `customer_lifetime_value.csv` with 1,500 customer records featuring mixed categorical attributes (device), continuous metrics (average cart value), discrete counters (annual visits), and lifetime revenue values.

### Step 2: Run Autonomous Multi-Agent Loop
```bash
python run_agentic_pipeline.py
```
- **Architect Turn**: Inspects column types, spots identifiers (`customer_id`), classifies problem as `REGRESSION`, and sets primary evaluation metric to $R^2$ and RMSE.
- **Coder Turn**: Generates `ColumnTransformer` with `StandardScaler` for numeric values and `OneHotEncoder` for categorical values, followed by `HistGradientBoostingRegressor`.
- **Reviewer Turn**: Executes pipeline in sandbox, confirms zero exceptions, checks regression score ($R^2 > 0.94$), and writes out `verified_agentic_pipeline.py`.

---

## 6. Production Deployment Summary
| Attribute | Specification |
|---|---|
| **Paradigm** | Agentic AI (Multi-Agent LLM Orchestration & Self-Healing Execution) |
| **Output** | Production-ready, human-readable Python pipeline code (`.py`) |
| **Execution Latency** | Instantaneous inference once generated and compiled (5 - 20 ms) |
| **Self-Correction** | Automatic runtime error trapping and multi-turn iterative repair |
| **Ideal Use Case** | Bespoke enterprise problem formulation, multimodal AutoML, automated code reviews, transparent pipeline generation |
