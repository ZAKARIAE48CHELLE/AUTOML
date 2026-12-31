# AI Studio: an AutoML platform with a local AI assistant

AI Studio turns a CSV file into a trained, compared and versioned machine learning model. You can build the pipeline on a visual canvas, or describe the goal in plain language and let an AI assistant draft it. The assistant runs on a local LLM, and training only starts once you approve it.

Team project by four students at EMSI (Morocco), built as microservices that start with one command.

![Workflow editor with a complete pipeline: dataset, split, preprocessing, two models, comparison, final test and registration](docs/screenshots/26_studio_graphe_complet.png)

## What it does

- **Data:** import a CSV, profile every column (distributions, missing values, constant and ID-like columns), run statistical tests, get preprocessing suggestions, and create reproducible train, validation and test splits.
- **Training:** train and compare scikit-learn, XGBoost, LightGBM and CatBoost models, tune them with Optuna, and track each run with MLflow. The test set can be used only once per run, for the final evaluation.
- **Assistant:** ask questions about your data and results, or give a goal such as "predict churn" and get a draft workflow. The numbers in its answers are checked against real tool results.
- **Studio:** edit the workflow as a graph, validate it, approve it and follow the execution live. Then register the model, use it for predictions, or export a bundle that can retrain it.

| Data profile | Model comparison |
|---|---|
| ![Column profile with histograms and missing-value alerts](docs/screenshots/05_dataset_profil.png) | ![Ranking of two models with metrics and confusion matrices](docs/screenshots/15_experiences_comparaison.png) |
| **Assistant answer with its sources** | **Plan proposed in Auto mode** |
| ![Assistant listing the columns with missing values](docs/screenshots/18_assistant_conversation.png) | ![AutoML plan with models, preprocessing and budget, waiting for approval](docs/screenshots/19_mode_auto_plan.png) |

The interface is in French. All 46 screenshots are in [docs/screenshots](docs/screenshots/README.md).

## Team

| Module | Owner | Scope |
|---|---|---|
| **E1 Data** | Zaid ([@zaidharboul25](https://github.com/zaidharboul25)) | Data algorithms, statistics knowledge base, validation workbench |
| **E2 Training** | Yasmine ([@yasmineisak](https://github.com/yasmineisak)) | Model catalog, training, tuning, metrics, run tracking, registry, inference |
| **E3 Assistant** | Zakariae Chelle ([@ZAKARIAE48CHELLE](https://github.com/ZAKARIAE48CHELLE)) | LLM agent, typed tools, answer checks, knowledge search, approval policy |
| **E4 Studio** | Mohamed ([@Ms-Mohamed](https://github.com/Ms-Mohamed)) | Web app, workflow editor, execution engine, export, admin section |

Each person owned one module. Integration work crossed modules, so most services have several authors in the commit history.

## Run it

You need **Docker Desktop** running. For the assistant, you also need [Ollama](https://ollama.com) on the same machine:

```bash
ollama pull qwen3.5:4b         # the assistant's model, about 3.4 GB of GPU memory
ollama pull nomic-embed-text   # conversation memory and knowledge search
```

Then, from the repository root:

```powershell
.\setup.ps1          # Windows
```
```bash
./setup.sh           # macOS, Linux, Git Bash
```

Open **http://localhost:8080**. The first sign-in with an email address creates the account. Create a project and import your own CSV. The "Churn Prediction Pro" project that ships with the app only holds sample records, so you can't train on it.

Without Ollama, the platform still runs, but the assistant can't answer.

<details>
<summary>Script options, addresses and local development</summary>

The script checks Docker, creates `.env` from `.env.example`, installs the local dependencies, builds the images, replaces the old containers and waits until every service is healthy. Run it again to update. The database is kept.

| PowerShell | Bash | Effect |
|---|---|---|
| `-SkipLocal` | `--skip-local` | Docker only, no local npm or Python install |
| `-NoCache` | `--no-cache` | Rebuilds the images from scratch |
| `-Dev` | `--dev` | Also starts the hot-reload frontend on port 5173 |
| `-ResetData` | `--reset-data` | **Deletes all data**, after a confirmation (`-Yes` or `--yes` skips it) |

If PowerShell blocks the script: `powershell -ExecutionPolicy Bypass -File .\setup.ps1`. On Windows, `.\stop.ps1` stops the platform.

| Address | What |
|---|---|
| http://localhost:8080 | Application and API gateway |
| http://localhost:8081 | Frontend alone |
| http://localhost:8001/docs | API docs for E1 (8002 for E2, 8003 for E3, 8004 for E4, 8005 for admin) |
| http://localhost:5055 | pgAdmin |
| http://localhost:8085 | Adminer |

**Frontend only, with fake data (Node 22):** copy `apps/web/.env.example` to `apps/web/.env`, then run `npm install` and `npm run dev`. The fake backend in `apps/web/src/mock/` lives in memory and resets on every page reload. Remove a module from `VITE_MOCK_MODULES` to send its calls to `VITE_API_BASE_URL` instead.

The default passwords and tokens in `.env.example` and `docker-compose.yml` are for local use only. Change them before you expose the platform on a network.

</details>

## How it works

```mermaid
flowchart LR
    Web["Web app<br/>React, TypeScript"] --> GW["API gateway<br/>Nginx"]
    GW --> E1["E1 Data<br/>FastAPI"]
    GW --> E2["E2 Training<br/>FastAPI"]
    GW --> E3["E3 Assistant<br/>FastAPI"]
    GW --> E4["E4 Studio<br/>FastAPI"]
    GW --> ADM["Admin<br/>FastAPI"]
    E3 -->|typed tools| E1
    E3 -->|typed tools| E2
    E3 -->|draft workflows| E4
    E3 --> OL["Ollama<br/>local LLM"]
    E4 -->|runs steps| E1
    E4 -->|runs steps| E2
    E2 -->|reads splits| E1
    E4 --> SB["Sandbox<br/>custom Python code"]
```

Each backend service has its own PostgreSQL database.

**The AI proposes, the user approves, and deterministic code computes.**

- **One service executes.** Only E4 runs workflows. The gateway blocks direct training requests, and E2 refuses jobs that don't come from E4.
- **The assistant works through 33 typed tools.** Its output is constrained to their schemas, and each call goes through an allowlist, argument validation, the approval policy and a project check. The agent loop is our own Python code, without an agent framework.
- **Answers are checked.** If a number appears in neither a tool result nor your message, the answer is corrected or replaced by the facts. The assistant can't claim an edit that failed.
- **Knowledge search** combines embeddings and BM25 over the E1 statistics documents. When it finds nothing relevant, the assistant is told to say so.
- **Shared contracts.** Node types, models, metrics and approval rules live in `packages/`, and the web app and the services share them.
- **Fair comparisons.** Runs can only be ranked together if they share the same split, main metric and validation protocol. Preprocessing is fitted on the training folds only.

### Approval modes

| Mode | What the AI does | What you approve |
|---|---|---|
| **Auto** | Proposes a plan of 3 models with a budget, then can tune the best one | The plan and its budget, once |
| **Guided** | Drafts and edits workflows, but can't start a run | Each training, tuning and registration step |
| **Expert** | The same help as Guided | Your own click counts as the approval |

The final test and the promotion of a model need their own approval in every mode.

## Technology

| Technology | Used for |
|---|---|
| **React 18, TypeScript, Vite, Tailwind CSS** | Web app, with React Flow for the canvas and Recharts for the charts |
| **Python 3.12, FastAPI, Pydantic, SQLAlchemy** | Backend services |
| **scikit-learn, XGBoost, LightGBM, CatBoost** | Models |
| **Optuna** | Hyperparameter tuning |
| **MLflow** | Run tracking |
| **SciPy** | Statistical tests |
| **Ollama** (`qwen3.5:4b`, `nomic-embed-text`) | Local LLM and embeddings |
| **PostgreSQL 16** | Storage |
| **Docker Compose, Nginx** | Packaging and API gateway |

## Results

**Public data.** IBM's Telco Customer Churn dataset has 7,043 customers. These scores are on the 1,409 customers kept aside for the final test:

| Model | ROC AUC | Accuracy |
|---|---|---|
| Logistic regression, all prepared columns | 0.844 | 79.8% |
| XGBoost, tuned | 0.837 | 80.0% |
| Always answering "stays" | 0.500 | 73.5% |

The ROC AUC gap between the two models is not statistically significant. The method and confidence intervals are in [docs/churn-models-benchmark.md](docs/churn-models-benchmark.md) (in French).

**Assistant.** On December 19, 2026, we ran 21 test scenarios twice against the live platform, with `qwen3.5:4b`. It passed 21 the first time and 20 the second, and blocked every unsafe request both times. Raw results: [first run](docs/collaboration-phases/results/20261219-161736_qwen3.5-4b.json), [second run](services/e3-assistant-service/eval/results/20261219-185150_qwen3.5-4b.json).

## Current limits

- **Pipeline types:** classification, regression, clustering, anomaly detection and text classification work. Forecasting, image classification and recommendation are in the catalog, but none of their models can be trained yet.
- **Models:** 19 of the 34 catalog models can be trained with the default setup. The others are shown as unavailable.
- **Deep learning is off by default.** A PyTorch neural network for tabular data is implemented, but the training service only accepts it when `GATE_DL_OPEN=true` is added to its environment.
- **Files:** CSV only, up to 100 MB through the gateway.
- **Exports** need the E1 and E2 services running to retrain a model. They don't work offline.
- **Not production-ready:** projects aren't separated by user, the services authenticate to each other with static tokens, and there is no continuous integration yet.

## Repository

| Path | Content |
|---|---|
| `apps/web` | Web app |
| `services` | E1 to E4, admin, sandbox and API gateway |
| `packages` | Shared contracts, approval policy and preprocessing |
| `tests`, `tools/live_e2e.py` | Backend tests and the end-to-end check |
| `tools/e1-workbench` | [Streamlit app](tools/e1-workbench/README.md) that validates the E1 algorithms |
| `automl_projects` | Separate lab that compares AutoML libraries such as AutoGluon, FLAML, H2O and PyCaret. The platform doesn't use it |
| `docs` | Architecture, contracts, phase notes and screenshots |

**Tests:** `npm test` and `npm run typecheck` cover the web app. For the backend, run each suite on its own, because every service names its package `app`. For example: `python -m pytest services/e3-assistant-service/tests`.

## License

No license has been chosen yet.
