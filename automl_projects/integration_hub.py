"""
Automl Projects Integration Hub
Unified backend orchestrator integrating all 8 AutoML projects:
1. AutoGluon (Multi-layer Stacking)
2. FLAML (Budget Search)
3. H2O AutoML (In-Memory JVM / MOJO)
4. PyCaret (OOP MLOps Pipeline)
5. TPOT (Genetic Programming Trees)
6. Auto-sklearn (SMAC3 + Meta-Learning)
7. TabPFN (Tabular Foundation Models)
8. Agentic AutoML (LLM plans, fixed code trains)
"""

import os
import sys
import time
import json
import traceback
import importlib.util
import numpy as np
import pandas as pd

# Add project root and subproject dirs to sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def load_project_script(folder: str, script_name: str):
    """Dynamically load module from subproject directory (handles names starting with numbers)."""
    script_path = os.path.join(BASE_DIR, folder, f"{script_name}.py")
    module_name = f"{folder}_{script_name}"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

PROJECTS_META = {
    "01_autogluon": {
        "id": "01_autogluon",
        "name": "AutoGluon",
        "folder": "01_autogluon_project",
        "creator": "Amazon Web Services (AWS)",
        "paradigm": "Multi-layer Stacking & Ensembling + Tabular Foundation Models",
        "dataset_name": "Customer Churn Prediction",
        "target": "churn",
        "task_type": "Binary Classification",
        "latency": "1 - 5 ms (ONNX) / 15 ms (PyTorch)",
        "serialization": "ONNX Graph / PyTorch / Pickle",
        "badge_color": "indigo",
        "constraint_tags": ["max_accuracy", "low_latency"],
        "description": "Ranked #1 on the TabArena benchmark. Ensembles diverse model families (XGBoost, CatBoost, LightGBM, Neural Nets) with out-of-fold multi-layer stacking.",
        "sample_input": {
            "age": 34,
            "tenure_months": 8,
            "monthly_charges": 85.5,
            "contract_type": "Month-to-month",
            "payment_method": "Electronic check",
            "support_tickets": 3,
            "streaming_service": "Yes",
            "total_charges": 684.0
        }
    },
    "02_flaml": {
        "id": "02_flaml",
        "name": "FLAML",
        "folder": "02_flaml_project",
        "creator": "Microsoft Research",
        "paradigm": "Budget Search (BlendSearch) & Frugal Optimization",
        "dataset_name": "Loan Default Risk Prediction",
        "target": "loan_status",
        "task_type": "Binary Classification",
        "latency": "10 - 20 ms",
        "serialization": "Scikit-learn Pickle / Joblib / MLflow",
        "badge_color": "emerald",
        "constraint_tags": ["tight_budget"],
        "description": "Fast and lightweight AutoML powered by BlendSearch. Finds optimal models under strict compute or time constraints (e.g. 30s budget).",
        "sample_input": {
            "annual_income": 65000.0,
            "credit_score": 640,
            "loan_amount": 18000.0,
            "debt_to_income": 0.32,
            "employment_years": 4,
            "home_ownership": "RENT",
            "loan_intent": "PERSONAL"
        }
    },
    "03_h2o_automl": {
        "id": "03_h2o_automl",
        "name": "H2O AutoML",
        "folder": "03_h2o_automl_project",
        "creator": "H2O.ai",
        "paradigm": "Distributed In-Memory Engine on JVM + Stacked Ensembles",
        "dataset_name": "Employee Attrition Analytics",
        "target": "attrition",
        "task_type": "Binary Classification",
        "latency": "< 1 ms (MOJO Java/C++)",
        "serialization": "Binary MOJO .zip / POJO Pure Java",
        "badge_color": "amber",
        "constraint_tags": ["ultra_low_latency", "low_latency"],
        "description": "Enterprise in-memory distributed algorithms. Trains Stacked Ensembles and exports to binary MOJO for sub-millisecond serving with zero Python dependency.",
        "sample_input": {
            "age": 31,
            "department": "Sales",
            "monthly_income": 4200,
            "distance_from_home": 18,
            "job_satisfaction": 2,
            "work_life_balance": 2,
            "years_at_company": 3,
            "overtime": "Yes",
            "num_companies_worked": 4
        }
    },
    "04_pycaret": {
        "id": "04_pycaret",
        "name": "PyCaret",
        "folder": "04_pycaret_project",
        "creator": "PyCaret Community",
        "paradigm": "Low-Code OOP MLOps Experimentation Wrapper",
        "dataset_name": "Cardiovascular Disease Diagnosis",
        "target": "heart_disease",
        "task_type": "Binary Classification",
        "latency": "10 - 50 ms",
        "serialization": "End-to-End Scikit-learn Pipeline .pkl / MLflow",
        "badge_color": "rose",
        "constraint_tags": ["mlops"],
        "description": "Low-code object-oriented pipeline orchestrator. Automates end-to-end preprocessing, compares 15+ models, tunes hyperparameters, and exports unified pipelines.",
        "sample_input": {
            "age": 58,
            "sex": "Male",
            "chest_pain_type": "ASY",
            "resting_bp": 145,
            "cholesterol": 275,
            "fasting_bs": 1,
            "max_heart_rate": 128,
            "exercise_angina": "Y"
        }
    },
    "05_tpot": {
        "id": "05_tpot",
        "name": "TPOT",
        "folder": "05_tpot_project",
        "creator": "Epistasis Lab / DEAP",
        "paradigm": "Genetic Programming (Evolutionary Algorithms)",
        "dataset_name": "Network Intrusion & Cyber Anomaly Detection",
        "target": "is_intrusion",
        "task_type": "Binary Classification",
        "latency": "5 - 20 ms",
        "serialization": "Native Python Source Code (.py)",
        "badge_color": "cyan",
        "constraint_tags": ["white_box"],
        "description": "Uses genetic programming to evolve scikit-learn pipelines. Exports 100% native, auditable Python code requiring zero TPOT runtime dependencies.",
        "sample_input": {
            "duration": 1.25,
            "protocol_type": "TCP",
            "service": "http",
            "src_bytes": 48200,
            "dst_bytes": 85,
            "failed_logins": 2,
            "logged_in": 0,
            "count_srv": 42,
            "same_srv_rate": 0.25,
            "diff_srv_rate": 0.75
        }
    },
    "06_autosklearn": {
        "id": "06_autosklearn",
        "name": "Auto-sklearn",
        "folder": "06_autosklearn_project",
        "creator": "AutoML Freiburg",
        "paradigm": "Meta-Learning (OpenML) + Bayesian Optimization (SMAC3)",
        "dataset_name": "Bank Term Deposit Subscription",
        "target": "subscribed",
        "task_type": "Binary Classification",
        "latency": "10 - 50 ms",
        "serialization": "Scikit-learn Pipeline .pkl",
        "badge_color": "blue",
        "constraint_tags": ["max_accuracy"],
        "description": "AutoML pioneer combining OpenML dataset meta-features for warm starting and SMAC3 Bayesian optimization. Linux/Docker containerized architecture.",
        "sample_input": {
            "age": 44,
            "balance": 3500,
            "duration": 420,
            "campaign": 2,
            "pdays": 45,
            "previous": 1,
            "housing": 0,
            "loan": 0
        }
    },
    "07_tabpfn": {
        "id": "07_tabpfn",
        "name": "TabPFN",
        "folder": "07_tabpfn_project",
        "creator": "Prior-Data Fitted Networks / Nature 2025",
        "paradigm": "Tabular Foundation Models (In-Context Learning)",
        "dataset_name": "Clinical Drug Response & Genetic Biomarkers",
        "target": "drug_response",
        "task_type": "Binary Classification",
        "latency": "5 - 30 ms (GPU) / 40 ms (CPU)",
        "serialization": "PyTorch Transformer Weights",
        "badge_color": "violet",
        "constraint_tags": ["zero_shot", "tight_budget"],
        "description": "Pre-trained Transformer foundation model for tabular data. Solves tasks zero-shot in a single forward pass with ZERO training time (0 seconds fit).",
        "sample_input": {
            "biomarker_01": 0.85,
            "biomarker_02": -0.42,
            "biomarker_03": 1.15,
            "biomarker_04": -0.22,
            "biomarker_05": 0.95,
            "biomarker_06": 0.35,
            "biomarker_07": -0.80,
            "biomarker_08": 0.55,
            "biomarker_09": 0.12,
            "biomarker_10": -0.30
        }
    },
    "08_agentic_automl": {
        "id": "08_agentic_automl",
        "name": "Agentic AutoML",
        "folder": "08_agentic_automl_project",
        "creator": "Local LLM (Ollama) + scikit-learn",
        "paradigm": "LLM Plans, Fixed Code Trains",
        "dataset_name": "Customer Lifetime Value (CLV)",
        "target": "customer_lifetime_value",
        "task_type": "Continuous Regression",
        "latency": "Not measured",
        "serialization": "Scikit-learn pipeline (joblib)",
        "badge_color": "purple",
        "constraint_tags": ["white_box"],
        "description": "A local LLM proposes models and settings as JSON. Fixed code checks the plan, trains the models and chooses the best validation score. The LLM never writes or runs code.",
        "sample_input": {
            "age": 38,
            "device": "iOS",
            "annual_visits": 18,
            "avg_cart_value": 92.50,
            "loyalty_member": 1,
            "discount_affinity": 0.15
        }
    }
}


# =========================================================================
# HOW EACH LIBRARY SEARCHES (reference theory, not results from a run)
# =========================================================================
SELECTION_PROCESS_META = {
    "01_autogluon": {
        "search_strategy": "Multi-layer Stacking & Ensembling",
        "search_mechanism": "AutoGluon avoids brute-force hyperparameter tuning. Instead, it trains multiple diverse model families on k-fold Out-Of-Fold (OOF) cross-validation. The OOF predictions from Layer 1 models become new meta-features for Layer 2 models, creating a deep multi-layer stack without data leakage.",
        "candidate_pool": [
            {"model": "LightGBM (GBDT)", "role": "Fast tree baseline with gradient boosting", "speed": "Fast", "memory": "Low"},
            {"model": "CatBoost", "role": "Excels on categorical features with target encoding", "speed": "Moderate", "memory": "Medium"},
            {"model": "XGBoost", "role": "Robust regularized gradient boosting trees", "speed": "Moderate", "memory": "Medium"},
            {"model": "Random Forest / ExtraTrees", "role": "High-variance reduction bagging estimators", "speed": "Fast", "memory": "Low"},
            {"model": "NeuralNetFastAI / PyTorch", "role": "Multi-layer perceptron for non-linear interactions", "speed": "Slow", "memory": "High (GPU)"},
            {"model": "WeightedEnsemble_L2", "role": "Caruana-style greedy ensemble selection", "speed": "Instant", "memory": "Low"}
        ],
        "selection_rules": [
            "1. Run 5-fold cross-validation on all base estimators in Layer 1.",
            "2. Generate out-of-fold prediction matrices to prevent target leakage.",
            "3. Layer 2 meta-learners ingest both original features and Layer 1 prediction probabilities.",
            "4. Prune underperforming models whose validation contribution does not exceed marginal weight threshold.",
            "5. Final ensemble optimizes weights via coordinate descent on validation metric (ROC-AUC / LogLoss)."
        ],
        "integration_recipe": '''# Integration in services/e2-training-service/app/adapters/autogluon_adapter.py
from autogluon.tabular import TabularPredictor
import pandas as pd

class AutoGluonAdapter:
    def __init__(self, target_column: str, eval_metric: str = "roc_auc", time_limit: int = 120):
        self.target = target_column
        self.metric = eval_metric
        self.time_limit = time_limit
        self.predictor = None

    def fit(self, train_df: pd.DataFrame, presets: str = "medium_quality"):
        self.predictor = TabularPredictor(
            label=self.target,
            eval_metric=self.metric,
            path="./models_storage/autogluon"
        ).fit(
            train_data=train_df,
            presets=presets,
            time_limit=self.time_limit
        )
        return self.predictor.leaderboard(silent=True)

    def predict(self, input_df: pd.DataFrame):
        return self.predictor.predict(input_df)

    def export_onnx(self, output_path: str):
        # Convert winning neural or tree model to ONNX for non-python microservices
        pass
'''
    },
    "02_flaml": {
        "search_strategy": "BlendSearch (Cost-Frugal Stochastic Local + Global Search)",
        "search_mechanism": "FLAML uses BlendSearch, an algorithm designed by Microsoft Research that alternates between global Bayesian exploration and cost-frugal local exploitation. It dynamically prioritizes cheap models (e.g., LightGBM with small tree depths) before committing compute to heavier estimators.",
        "candidate_pool": [
            {"model": "LightGBM (lgbm)", "role": "Primary workhorse tested first due to low cost-per-eval", "speed": "Very Fast", "memory": "Low"},
            {"model": "Random Forest (rf)", "role": "Stable baseline across tabular structures", "speed": "Fast", "memory": "Low"},
            {"model": "XGBoost (xgboost)", "role": "Deep exploration when budget permits", "speed": "Moderate", "memory": "Medium"},
            {"model": "Extra Trees (extra_tree)", "role": "Extreme randomization for variance reduction", "speed": "Fast", "memory": "Low"},
            {"model": "CatBoost (catboost)", "role": "Engaged when high-cardinality categoricals exist", "speed": "Moderate", "memory": "Medium"}
        ],
        "selection_rules": [
            "1. Rank candidate algorithms by historical cost-per-evaluation on tabular benchmarks.",
            "2. Start search with minimal hyperparameter bounds (small trees, high learning rate) to get instant baseline.",
            "3. Gradually scale search space along the low-cost gradient until time_budget is reached.",
            "4. Prune configurations that fail early-stopping criteria on validation folds.",
            "5. Save the overall best estimator with smallest validation loss."
        ],
        "integration_recipe": '''# Integration in services/e2-training-service/app/adapters/flaml_adapter.py
from flaml import AutoML
import joblib

class FLAMLAdapter:
    def __init__(self, time_budget_seconds: int = 60, metric: str = "roc_auc"):
        self.time_budget = time_budget_seconds
        self.metric = metric
        self.automl = AutoML()

    def fit(self, X_train, y_train, task="classification"):
        settings = {
            "time_budget": self.time_budget,
            "metric": self.metric,
            "task": task,
            "estimator_list": ["lgbm", "rf", "xgboost", "extra_tree"],
            "seed": 42
        }
        self.automl.fit(X_train=X_train, y_train=y_train, **settings)
        return {
            "best_estimator": self.automl.best_estimator,
            "best_loss": self.automl.best_loss,
            "time_spent": self.automl.time_to_find_best_model
        }

    def save(self, file_path: str):
        joblib.dump(self.automl, file_path)
'''
    },
    "03_h2o_automl": {
        "search_strategy": "In-Memory Distributed Random Grids + Stacked Ensembles",
        "search_mechanism": "H2O initializes an in-memory JVM distributed cluster. It partitions datasets across memory cores and runs parallel random grid searches over 5 model families. At the end, it automatically constructs two Stacked Ensembles: 'All Models' (Super Learner combining every trained model) and 'Best of Family' (combining only the top model from each family).",
        "candidate_pool": [
            {"model": "Distributed Random Forest (DRF)", "role": "Parallel bagging forest", "speed": "Fast", "memory": "JVM Managed"},
            {"model": "Generalized Linear Model (GLM)", "role": "Elastic net regression/classification", "speed": "Very Fast", "memory": "Minimal"},
            {"model": "Gradient Boosting Machine (GBM)", "role": "H2O distributed tree booster", "speed": "Moderate", "memory": "JVM Managed"},
            {"model": "XGBoost (Native JVM wrapper)", "role": "High performance gradient boosting", "speed": "Fast", "memory": "JVM Managed"},
            {"model": "DeepLearning (Multi-layer perceptron)", "role": "Distributed feed-forward neural net", "speed": "Slow", "memory": "High"},
            {"model": "StackedEnsemble_AllModels", "role": "Super learner meta-model combining all runs", "speed": "Instant", "memory": "Low"},
            {"model": "StackedEnsemble_BestOfFamily", "role": "Meta-model combining only winners of each family", "speed": "Instant", "memory": "Low"}
        ],
        "selection_rules": [
            "1. Distribute training frame into H2O in-memory cluster (H2OFrame).",
            "2. Train GLM baseline first for instant benchmark and coefficient profiling.",
            "3. Launch parallel random grid search for GBM and XGBoost.",
            "4. Enforce max_models or max_runtime_secs strict limits.",
            "5. Build Level-1 meta-predictions for all successful models.",
            "6. Fit regularized GLM meta-learner to compute final ensemble weights.",
            "7. Export winning leader as standalone binary MOJO for < 1ms serving."
        ],
        "integration_recipe": '''# Integration in services/e2-training-service/app/adapters/h2o_adapter.py
import h2o
from h2o.automl import H2OAutoML

class H2OAutoMLAdapter:
    def __init__(self, max_runtime_secs: int = 120, max_models: int = 10):
        self.max_runtime = max_runtime_secs
        self.max_models = max_models
        h2o.init(nthreads=-1, max_mem_size="4G")

    def fit(self, pandas_df, target_col: str):
        hf = h2o.H2OFrame(pandas_df)
        hf[target_col] = hf[target_col].asfactor()
        x = [c for c in hf.columns if c != target_col]
        
        aml = H2OAutoML(max_runtime_secs=self.max_runtime, max_models=self.max_models, seed=42)
        aml.train(x=x, y=target_col, training_frame=hf)
        
        # Download standalone MOJO zip (no Python required for serving!)
        mojo_path = aml.leader.download_mojo(path="./models_storage", get_genmodel_jar=True)
        return aml.leaderboard.as_data_frame(), mojo_path
'''
    },
    "04_pycaret": {
        "search_strategy": "Model Race Tournament + Optuna Bayesian Hyperparameter Tuning",
        "search_mechanism": "PyCaret's `compare_models()` implements an automated model race tournament. It runs 10-fold cross-validation on 15+ candidate models simultaneously using default parameters, ranks them on a multi-metric scoreboard, selects the top performers, and passes them to `tune_model()` where Optuna fine-tunes hyperparameters.",
        "candidate_pool": [
            {"model": "Logistic Regression / Ridge", "role": "Linear probabilistic baseline", "speed": "Very Fast", "memory": "Minimal"},
            {"model": "Random Forest / Extra Trees", "role": "Ensemble bagging trees", "speed": "Fast", "memory": "Low"},
            {"model": "LightGBM / XGBoost / CatBoost", "role": "Boosting architectures", "speed": "Moderate", "memory": "Medium"},
            {"model": "K-Nearest Neighbors / Naive Bayes", "role": "Non-parametric & probabilistic baselines", "speed": "Fast", "memory": "Low"},
            {"model": "Linear Discriminant Analysis (LDA)", "role": "Dimensional projection classification", "speed": "Very Fast", "memory": "Minimal"}
        ],
        "selection_rules": [
            "1. Automated data preprocessing (imputation, encoding, scaling, variance threshold).",
            "2. Evaluate 15+ candidate models on identical cross-validation folds.",
            "3. Compute multi-metric matrix: Accuracy, AUC, Recall, Precision, F1, Kappa, MCC.",
            "4. Rank models based on user's target metric (e.g. sort='AUC').",
            "5. Apply Optuna Bayesian search to fine-tune winning model's parameters.",
            "6. Finalize pipeline on 100% of data and export single serialized .pkl artifact."
        ],
        "integration_recipe": '''# Integration in services/e2-training-service/app/adapters/pycaret_adapter.py
from pycaret.classification import ClassificationExperiment

class PyCaretAdapter:
    def __init__(self, target_column: str):
        self.target = target_column
        self.exp = ClassificationExperiment()

    def fit_and_select(self, df):
        self.exp.setup(data=df, target=self.target, train_size=0.8, normalize=True, verbose=False)
        best_model = self.exp.compare_models(n_select=1, sort='AUC')
        tuned_model = self.exp.tune_model(best_model, optimize='AUC')
        final_pipeline = self.exp.finalize_model(tuned_model)
        self.exp.save_model(final_pipeline, './models_storage/pycaret_pipeline')
        return final_pipeline
'''
    },
    "05_tpot": {
        "search_strategy": "Genetic Programming (DEAP Evolutionary Algorithms)",
        "search_mechanism": "TPOT treats machine learning pipelines as genetic tree structures. Nodes represent preprocessing transformers, feature selectors, and model estimators. It uses evolutionary biology principles (mutation, crossover, selection) over successive generations to discover optimal pipeline trees along the Pareto frontier.",
        "candidate_pool": [
            {"model": "ExtraTreesClassifier / RandomForest", "role": "Tree estimators with diverse splitting criteria", "speed": "Fast", "memory": "Low"},
            {"model": "GradientBoostingClassifier", "role": "Sequential residual boosting", "speed": "Moderate", "memory": "Medium"},
            {"model": "RobustScaler / StandardScaler / MinMaxScaler", "role": "Feature transformation nodes", "speed": "Instant", "memory": "Minimal"},
            {"model": "PCA / FastICA", "role": "Dimensionality reduction nodes", "speed": "Fast", "memory": "Low"},
            {"model": "SelectPercentile / VarianceThreshold", "role": "Feature selection nodes", "speed": "Fast", "memory": "Minimal"}
        ],
        "selection_rules": [
            "1. Initialize population of $P$ random pipeline trees (e.g., population_size=20).",
            "2. For each pipeline, evaluate fitness using cross-validated scoring (ROC-AUC).",
            "3. Multi-objective Pareto optimization: Maximize fitness while minimizing pipeline tree complexity (number of operators).",
            "4. Apply genetic crossover (swap subtrees between two high-performing pipelines).",
            "5. Apply genetic mutation (randomly alter hyperparameters, insert scalers or replace estimators).",
            "6. Terminate after $G$ generations and export 100% clean, auditable native Python code (.py)."
        ],
        "integration_recipe": '''# Integration in services/e2-training-service/app/adapters/tpot_adapter.py
from tpot import TPOTClassifier

class TPOTAdapter:
    def __init__(self, generations: int = 5, population_size: int = 20):
        self.tpot = TPOTClassifier(
            generations=generations,
            population_size=population_size,
            scoring="roc_auc",
            cv=3,
            verbosity=2
        )

    def fit(self, X_train, y_train):
        self.tpot.fit(X_train, y_train)
        # Exports clean Python script with ZERO dependency on TPOT for serving!
        self.tpot.export("./models_storage/tpot_pipeline.py")
        return self.tpot.score(X_train, y_train)
'''
    },
    "06_autosklearn": {
        "search_strategy": "OpenML Meta-Learning Warm Start + SMAC3 Bayesian Search",
        "search_mechanism": "Auto-sklearn combines meta-learning with Bayesian optimization. When given a dataset, it extracts 38 meta-features (sample size, feature count, class entropy, skewness). It queries its OpenML database of thousands of past dataset runs to find similar datasets and warm-starts Bayesian optimization using the top 25 configurations that worked on them.",
        "candidate_pool": [
            {"model": "OpenML Meta-Learned Configurations", "role": "Top historical configurations used to jumpstart SMAC3", "speed": "Instant", "memory": "Low"},
            {"model": "Random Forest / Extra Trees", "role": "Ensemble classifiers", "speed": "Fast", "memory": "Low"},
            {"model": "Gradient Boosting (HistGradientBoosting)", "role": "Non-linear gradient boosted trees", "speed": "Moderate", "memory": "Medium"},
            {"model": "Support Vector Machines (Linear/RBF)", "role": "Kernel margin classifiers", "speed": "Moderate", "memory": "Medium"},
            {"model": "Post-Hoc Ensemble Selection (Caruana)", "role": "Greedy iterative ensemble building", "speed": "Fast", "memory": "Low"}
        ],
        "selection_rules": [
            "1. Extract meta-features from dataset $D$ (dimensionality, log(samples), sparsity, skewness).",
            "2. Compute distance $L1$ against OpenML repository meta-feature vectors.",
            "3. Initialize SMAC3 Bayesian surrogate model with top 25 nearest configurations.",
            "4. Run SMAC3 (Random Forest surrogate) to optimize hyperparameters and preprocessing.",
            "5. Combine top models using post-hoc Caruana ensemble selection with replacement."
        ],
        "integration_recipe": '''# Integration in services/e2-training-service/app/adapters/autosklearn_adapter.py
import autosklearn.classification

class AutoSklearnAdapter:
    def __init__(self, time_budget: int = 120):
        self.cls = autosklearn.classification.AutoSklearnClassifier(
            time_left_for_this_task=time_budget,
            per_run_time_limit=30,
            initial_configurations_via_metalearning=15,
            ensemble_kwargs={'ensemble_size': 20}
        )

    def fit(self, X_train, y_train):
        self.cls.fit(X_train, y_train)
        return self.cls.leaderboard()
'''
    },
    "07_tabpfn": {
        "search_strategy": "Zero-Shot In-Context Learning (Prior-Data Fitted Transformers)",
        "search_mechanism": "TabPFN represents the 2025/2026 paradigm shift: no iterative model selection or hyperparameter tuning is performed! TabPFN is a large Transformer model pre-trained on millions of synthetic causal structural equations and priors. The training dataset (X_train, y_train) is fed directly into the Transformer's attention context window.",
        "candidate_pool": [
            {"model": "TabPFN Transformer Foundation Model", "role": "Pre-trained Prior-Data Fitted Network with full attention", "speed": "0.00s Training (Forward Pass)", "memory": "GPU VRAM dependent"}
        ],
        "selection_rules": [
            "1. No algorithm selection required (Pre-trained foundation model replaces CASH).",
            "2. Encode tabular samples into embedding vectors.",
            "3. Training dataset (X_train, y_train) is placed into the self-attention context window.",
            "4. Test samples (X_test) are queried against the context in a single forward pass.",
            "5. Training time = 0.00 seconds (Zero gradient descent iterations)."
        ],
        "integration_recipe": '''# Integration in services/e2-training-service/app/adapters/tabpfn_adapter.py
from tabpfn import TabPFNClassifier

class TabPFNAdapter:
    def __init__(self, device: str = "cpu"):
        self.model = TabPFNClassifier(device=device, N_ensemble_configurations=8)

    def fit(self, X_train, y_train):
        # 0.00 seconds training time! Simply loads into context window
        self.model.fit(X_train, y_train)

    def predict_proba(self, X_test):
        return self.model.predict_proba(X_test)
'''
    },
    "08_agentic_automl": {
        "search_strategy": "LLM Plans, Fixed Code Trains",
        "search_mechanism": "A local LLM gets summary statistics about the columns, but no rows of data. It proposes models and settings as JSON. Fixed code checks the plan, cross-validates each model and sends the validation scores back for the next round. The LLM never writes or runs code and never sees test scores.",
        "candidate_pool": [
            {
                "model": "Linear model",
                "role": "Logistic regression, or ridge for regression",
                "speed": "Not measured",
                "memory": "Not measured"
            },
            {
                "model": "Random forest",
                "role": "Averages many decision trees",
                "speed": "Not measured",
                "memory": "Not measured"
            },
            {
                "model": "Extra trees",
                "role": "Like random forest, with more random splits",
                "speed": "Not measured",
                "memory": "Not measured"
            },
            {
                "model": "Gradient boosting",
                "role": "Each new tree corrects earlier errors",
                "speed": "Not measured",
                "memory": "Not measured"
            }
        ],
        "selection_rules": [
            "1. The LLM can only use the allowed models, and each setting has limits.",
            "2. Fixed code rejects invalid plans. The LLM can try to fix each plan up to twice.",
            "3. Fixed code cross-validates each candidate using only the training rows.",
            "4. Validation scores, but never test scores, go back to the LLM for the next round.",
            "5. Fixed code chooses the best mean validation score, then retrains that model on all the training rows."
        ],
        "integration_recipe": "# PROPOSAL: this is not in services/ yet.\n# E3 proposes a JSON plan -> the user approves it in E4 -> E2 trains it with fixed code."
    }
}


# =========================================================================
# EMSI INTEGRATION PROPOSALS (reference only: none of this exists in services/ yet)
# =========================================================================
INTEGRATION_PROPOSALS = {
    "01_autogluon": {
        "emsi_integration": {
            "target_service": "services/e2-training-service",
            "when_to_use": [
                "Primary requirement is peak tabular predictive accuracy (ranked #1 on TabArena).",
                "Dataset mixes numeric, categorical, text, or date columns without heavy manual feature engineering.",
                "Microservice can allocate 4GB+ RAM during async background training jobs."
            ],
            "when_to_avoid": [
                "Strict sub-millisecond (< 1ms) SLA in pure Java/JVM without ONNX runtime (prefer H2O MOJO).",
                "Strict regulatory white-box requirement forbidding ensemble stacking (prefer TPOT pure .py export).",
                "Tiny edge containers (< 500MB RAM/disk) where PyTorch/CatBoost/LightGBM wheels are too heavy."
            ],
            "catalog_entry_code": '''# Add to MODELS_CATALOG in services/e2-training-service/app/main.py
{
    "id": "automl_autogluon",
    "version": "1.1",
    "family": "automl_stacking",
    "label": "AutoGluon TabularPredictor",
    "task": ["classification", "regression"],
    "modality": "tabular",
    "params_schema": {
        "type": "object",
        "properties": {
            "presets": {"type": "string", "default": "medium_quality", "enum": ["best_quality", "high_quality", "medium_quality"]},
            "time_limit": {"type": "integer", "default": 120, "minimum": 15, "maximum": 3600},
            "num_bag_folds": {"type": "integer", "default": 5, "minimum": 0, "maximum": 10}
        }
    },
    "dependencies": ["autogluon.tabular>=1.1.0", "onnxruntime>=1.18.0"],
    "determinism": "tolerance",
    "deep_learning": True
}''',
            "adapter_code": '''# Create services/e2-training-service/app/adapters/autogluon_adapter.py
import os
import pandas as pd
from autogluon.tabular import TabularPredictor

class AutoGluonAdapter:
    def __init__(self, target_column: str, eval_metric: str = "roc_auc", time_limit: int = 120):
        self.target = target_column
        self.metric = eval_metric
        self.time_limit = time_limit
        self.predictor = None

    def fit(self, train_df: pd.DataFrame, presets: str = "medium_quality", save_dir: str = "./models_storage/autogluon"):
        os.makedirs(save_dir, exist_ok=True)
        self.predictor = TabularPredictor(
            label=self.target,
            eval_metric=self.metric,
            path=save_dir
        ).fit(train_data=train_df, presets=presets, time_limit=self.time_limit)
        return self.get_leaderboard()

    def get_leaderboard(self):
        lb = self.predictor.leaderboard(silent=True)
        return lb[["model", "score_val", "pred_time_val", "fit_time"]].to_dict(orient="records")

    def predict(self, input_df: pd.DataFrame):
        preds = self.predictor.predict(input_df).tolist()
        probs = self.predictor.predict_proba(input_df).values.tolist()
        return {"predictions": preds, "probabilities": probs}''',
            "service_wiring_code": '''# Wire into services/e2-training-service/app/main.py
from .adapters.autogluon_adapter import AutoGluonAdapter

@app.post("/training/automl/autogluon")
def train_autogluon_job(dataset_path: str, target: str, time_limit: int = 120):
    df = pd.read_parquet(dataset_path)
    adapter = AutoGluonAdapter(target_column=target, time_limit=time_limit)
    leaderboard = adapter.fit(df, presets="medium_quality")
    return {"status": "succeeded", "winner": leaderboard[0]["model"], "leaderboard": leaderboard}''',
            "dependencies_cli": "pip install autogluon.tabular[all] onnxruntime"
        }
    },
    "02_flaml": {
        "emsi_integration": {
            "target_service": "services/e2-training-service",
            "when_to_use": [
                "Cloud/CPU budget is constrained (2-4 vCPUs, no GPU) or rapid tuning iterations (< 60s) are needed.",
                "Your EMSI `e2-training-service` runs multiple concurrent student jobs on shared hardware.",
                "You need simple Scikit-Learn/Joblib serialization without PyTorch or JVM overhead."
            ],
            "when_to_avoid": [
                "Unbounded compute is available and every extra +0.5% accuracy from deep stacking matters (prefer AutoGluon).",
                "Sub-millisecond Java serving without Python runtime is mandatory (prefer H2O MOJO)."
            ],
            "catalog_entry_code": '''# Add to MODELS_CATALOG in services/e2-training-service/app/main.py
{
    "id": "automl_flaml",
    "version": "2.1",
    "family": "budget_automl",
    "label": "Microsoft FLAML BlendSearch",
    "task": ["classification", "regression"],
    "modality": "tabular",
    "params_schema": {
        "type": "object",
        "properties": {
            "time_budget": {"type": "integer", "default": 60, "minimum": 10, "maximum": 1800},
            "metric": {"type": "string", "default": "roc_auc"},
            "estimator_list": {"type": "array", "default": ["lgbm", "rf", "xgboost", "extra_tree"]}
        }
    },
    "dependencies": ["flaml>=2.1.0", "lightgbm>=4.0.0", "scikit-learn>=1.5.0"],
    "determinism": "exact",
    "deep_learning": False
}''',
            "adapter_code": '''# Create services/e2-training-service/app/adapters/flaml_adapter.py
import joblib
import pandas as pd
from flaml import AutoML

class FLAMLAdapter:
    def __init__(self, time_budget: int = 60, metric: str = "roc_auc"):
        self.time_budget = time_budget
        self.metric = metric
        self.automl = AutoML()

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, task: str = "classification"):
        self.automl.fit(
            X_train=X_train, y_train=y_train,
            task=task, time_budget=self.time_budget,
            metric=self.metric, estimator_list=["lgbm", "rf", "xgboost", "extra_tree"], seed=42
        )
        return self.get_leaderboard()

    def get_leaderboard(self):
        return [{
            "model": self.automl.best_estimator,
            "best_loss": float(self.automl.best_loss),
            "config": self.automl.best_config,
            "time_to_find_s": round(self.automl.time_to_find_best_model, 3)
        }]

    def predict(self, input_df: pd.DataFrame):
        return {
            "predictions": self.automl.predict(input_df).tolist(),
            "probabilities": self.automl.predict_proba(input_df).tolist()
        }

    def export(self, path: str = "./models_storage/flaml_model.pkl"):
        joblib.dump(self.automl, path)
        return path''',
            "service_wiring_code": '''# Wire into services/e2-training-service/app/main.py
from .adapters.flaml_adapter import FLAMLAdapter

@app.post("/training/automl/flaml")
def train_flaml_job(req: TrainingValidateRequest, time_budget: int = 60):
    adapter = FLAMLAdapter(time_budget=time_budget, metric="roc_auc")
    # Load split X_train, y_train from e1-data-service artifact
    summary = adapter.fit(X_train, y_train)
    return {"job_id": f"job_{uuid.uuid4().hex[:8]}", "status": "succeeded", "summary": summary}''',
            "dependencies_cli": "pip install \"flaml[automl]\" lightgbm xgboost scikit-learn"
        }
    },
    "03_h2o_automl": {
        "emsi_integration": {
            "target_service": "services/e2-training-service + Java/C++ Production Microservice",
            "when_to_use": [
                "Production SLA demands < 1 ms inference latency (real-time scoring, fraud, telecom routing).",
                "Downstream target service is Spring Boot / Java JVM or C++ and must NOT embed a Python interpreter.",
                "Medium-to-large tabular datasets benefiting from in-memory multi-core distribution."
            ],
            "when_to_avoid": [
                "Lightweight Python-only containers that cannot install a Java JDK/JRE (Java 8-17 required).",
                "Zero-shot micro-datasets (< 200 rows) where JVM cluster startup overhead (~2s) dominates runtime."
            ],
            "catalog_entry_code": '''# Add to MODELS_CATALOG in services/e2-training-service/app/main.py
{
    "id": "automl_h2o_mojo",
    "version": "3.46",
    "family": "distributed_jvm",
    "label": "H2O AutoML (MOJO Export)",
    "task": ["classification", "regression"],
    "modality": "tabular",
    "params_schema": {
        "type": "object",
        "properties": {
            "max_runtime_secs": {"type": "integer", "default": 120, "minimum": 20, "maximum": 3600},
            "max_models": {"type": "integer", "default": 10, "minimum": 2, "maximum": 50}
        }
    },
    "dependencies": ["h2o>=3.46.0", "openjdk-17-jre"],
    "determinism": "tolerance",
    "deep_learning": False
}''',
            "adapter_code": '''# Create services/e2-training-service/app/adapters/h2o_adapter.py
import h2o
from h2o.automl import H2OAutoML
import pandas as pd

class H2OAutoMLAdapter:
    def __init__(self, max_runtime_secs: int = 120, max_models: int = 10):
        self.max_runtime = max_runtime_secs
        self.max_models = max_models
        if not h2o.connection():
            h2o.init(nthreads=-1, max_mem_size="4G")

    def fit(self, train_df: pd.DataFrame, target_column: str):
        hf = h2o.H2OFrame(train_df)
        hf[target_column] = hf[target_column].asfactor()
        x = [c for c in hf.columns if c != target_column]
        self.aml = H2OAutoML(max_runtime_secs=self.max_runtime, max_models=self.max_models, seed=42)
        self.aml.train(x=x, y=target_column, training_frame=hf)
        return self.get_leaderboard()

    def get_leaderboard(self):
        return self.aml.leaderboard.as_data_frame().to_dict(orient="records")

    def export(self, output_dir: str = "./models_storage/h2o_mojo"):
        return self.aml.leader.download_mojo(path=output_dir, get_genmodel_jar=True)''',
            "service_wiring_code": '''# In Java Spring Boot production consumer (sub-millisecond without Python):
# EasyPredictModelWrapper model = new EasyPredictModelWrapper(MojoModel.load("h2o_model.zip"));
# BinomialModelPrediction p = model.predictBinomial(rowData);

# In services/e2-training-service/app/main.py:
from .adapters.h2o_adapter import H2OAutoMLAdapter''',
            "dependencies_cli": "pip install h2o  # Requires Java JDK/JRE 11 or 17 in PATH"
        }
    },
    "04_pycaret": {
        "emsi_integration": {
            "target_service": "services/e2-training-service + MLflow Tracking",
            "when_to_use": [
                "Rapid prototyping & MLOps lifecycle tracking (auto-logs experiments, hyperparameters & plots to MLflow).",
                "Team prefers high-level OOP Python experiments (`setup -> compare -> tune -> finalize`).",
                "SHAP interpretability & automatic preprocessing must be bundled in a single .pkl pipeline."
            ],
            "when_to_avoid": [
                "Strict Python version mismatch (PyCaret lags behind newest Python releases like 3.13 unless containerized).",
                "Strict < 2ms latency SLA where scikit-learn DataFrame transform overhead is too slow."
            ],
            "catalog_entry_code": '''# Add to MODELS_CATALOG in services/e2-training-service/app/main.py
{
    "id": "automl_pycaret",
    "version": "3.3",
    "family": "mlops_lowcode",
    "label": "PyCaret OOP Experiment + Optuna",
    "task": ["classification", "regression"],
    "modality": "tabular",
    "params_schema": {
        "type": "object",
        "properties": {
            "fold": {"type": "integer", "default": 10, "minimum": 2, "maximum": 20},
            "sort_metric": {"type": "string", "default": "AUC"},
            "log_experiment": {"type": "boolean", "default": True}
        }
    },
    "dependencies": ["pycaret>=3.3.0", "mlflow>=2.12.0"],
    "determinism": "tolerance",
    "deep_learning": False
}''',
            "adapter_code": '''# Create services/e2-training-service/app/adapters/pycaret_adapter.py
from pycaret.classification import ClassificationExperiment
import pandas as pd

class PyCaretAdapter:
    def __init__(self, target_column: str, sort_metric: str = "AUC"):
        self.target = target_column
        self.sort_metric = sort_metric
        self.exp = ClassificationExperiment()
        self.final_model = None

    def fit(self, df: pd.DataFrame, fold: int = 10):
        self.exp.setup(data=df, target=self.target, fold=fold, normalize=True, session_id=42, verbose=False)
        best = self.exp.compare_models(n_select=1, sort=self.sort_metric)
        tuned = self.exp.tune_model(best, optimize=self.sort_metric, search_library="optuna")
        self.final_model = self.exp.finalize_model(tuned)
        return self.get_leaderboard()

    def get_leaderboard(self):
        return self.exp.pull().reset_index().to_dict(orient="records")

    def predict(self, input_df: pd.DataFrame):
        preds = self.exp.predict_model(self.final_model, data=input_df)
        return preds[["prediction_label", "prediction_score"]].to_dict(orient="records")

    def export(self, path: str = "./models_storage/pycaret_pipeline"):
        self.exp.save_model(self.final_model, path)
        return f"{path}.pkl"''',
            "service_wiring_code": '''# Wire into services/e2-training-service/app/main.py
from .adapters.pycaret_adapter import PyCaretAdapter

@app.post("/training/automl/pycaret")
def train_pycaret_job(dataset_path: str, target: str):
    df = pd.read_csv(dataset_path)
    adapter = PyCaretAdapter(target_column=target, sort_metric="AUC")
    leaderboard = adapter.fit(df, fold=5)
    artifact = adapter.export()
    return {"status": "succeeded", "artifact": artifact, "leaderboard": leaderboard[:5]}''',
            "dependencies_cli": "pip install pycaret[full] mlflow  # Recommended Python 3.10 or 3.11 Docker image"
        }
    },
    "05_tpot": {
        "emsi_integration": {
            "target_service": "services/e2-training-service (Auditable Export Generator)",
            "when_to_use": [
                "Security, banking, healthcare, or defense compliance mandates human-readable Python source code.",
                "Production inference environment must NOT install any AutoML library (only standard scikit-learn).",
                "Custom feature transformations (scalers/PCA) need to be discovered jointly with the classifier."
            ],
            "when_to_avoid": [
                "Very tight training timeouts (< 30s) — genetic populations require multiple generations to converge.",
                "Huge datasets (> 500k rows) without GPU/Dask distribution."
            ],
            "catalog_entry_code": '''# Add to MODELS_CATALOG in services/e2-training-service/app/main.py
{
    "id": "automl_tpot",
    "version": "0.12",
    "family": "genetic_programming",
    "label": "TPOT Evolutionary Code Exporter",
    "task": ["classification", "regression"],
    "modality": "tabular",
    "params_schema": {
        "type": "object",
        "properties": {
            "generations": {"type": "integer", "default": 5, "minimum": 1, "maximum": 50},
            "population_size": {"type": "integer", "default": 20, "minimum": 5, "maximum": 100}
        }
    },
    "dependencies": ["tpot>=0.12.2", "deap>=1.4.1", "scikit-learn>=1.5.0"],
    "determinism": "exact",
    "deep_learning": False
}''',
            "adapter_code": '''# Create services/e2-training-service/app/adapters/tpot_adapter.py
from tpot import TPOTClassifier
import pandas as pd

class TPOTAdapter:
    def __init__(self, generations: int = 5, population_size: int = 20):
        self.tpot = TPOTClassifier(
            generations=generations, population_size=population_size,
            scoring="roc_auc", cv=3, random_state=42, verbosity=2
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.tpot.fit(X_train, y_train)
        return self.get_leaderboard()

    def get_leaderboard(self):
        return [
            {"pipeline": str(self.tpot.fitted_pipeline_), "cv_score": float(self.tpot.evaluated_individuals_[str(self.tpot._optimized_pipeline)]["internal_cv_score"])}
        ]

    def predict(self, input_df: pd.DataFrame):
        return {
            "predictions": self.tpot.predict(input_df).tolist(),
            "probabilities": self.tpot.predict_proba(input_df).tolist()
        }

    def export(self, output_path: str = "./models_storage/tpot_exported_pipeline.py"):
        self.tpot.export(output_path)
        return output_path''',
            "service_wiring_code": '''# Wire into services/e2-training-service/app/main.py & e4-studio-service ExportPage
from .adapters.tpot_adapter import TPOTAdapter

@app.post("/training/automl/tpot/export-code")
def export_tpot_python(dataset_path: str, target: str):
    adapter = TPOTAdapter(generations=5, population_size=20)
    adapter.fit(X_train, y_train)
    py_path = adapter.export()
    with open(py_path) as f:
        return {"source_code": f.read(), "dependencies": ["scikit-learn>=1.5.0"]}''',
            "dependencies_cli": "pip install tpot deap update_checker scikit-learn"
        }
    },
    "06_autosklearn": {
        "emsi_integration": {
            "target_service": "services/e2-training-service (Linux Docker Worker)",
            "when_to_use": [
                "Academic benchmarking or regulated Linux Kubernetes clusters requiring classic CASH meta-learning.",
                "When datasets resemble standard OpenML tabular benchmarks and benefit from warm-start priors."
            ],
            "when_to_avoid": [
                "Native Windows host execution without Docker/WSL2 (pynisher/SWIG require POSIX fork/resource limits).",
                "Zero-budget/instant runs where building a 32-trial SMAC archive takes too long."
            ],
            "catalog_entry_code": '''# Add to MODELS_CATALOG in services/e2-training-service/app/main.py
{
    "id": "automl_autosklearn",
    "version": "0.15",
    "family": "bayesian_cash",
    "label": "Auto-sklearn (SMAC3 + OpenML)",
    "task": ["classification", "regression"],
    "modality": "tabular",
    "params_schema": {
        "type": "object",
        "properties": {
            "time_left_for_this_task": {"type": "integer", "default": 120},
            "per_run_time_limit": {"type": "integer", "default": 30},
            "initial_configurations_via_metalearning": {"type": "integer", "default": 25}
        }
    },
    "dependencies": ["auto-sklearn>=0.15.0", "smac>=1.2", "linux-docker"],
    "determinism": "tolerance",
    "deep_learning": False
}''',
            "adapter_code": '''# Create services/e2-training-service/app/adapters/autosklearn_adapter.py (Linux container)
import autosklearn.classification
import joblib

class AutoSklearnAdapter:
    def __init__(self, time_budget: int = 120):
        self.cls = autosklearn.classification.AutoSklearnClassifier(
            time_left_for_this_task=time_budget,
            per_run_time_limit=30,
            initial_configurations_via_metalearning=25,
            ensemble_kwargs={"ensemble_size": 20}
        )

    def fit(self, X_train, y_train):
        self.cls.fit(X_train, y_train)
        return self.get_leaderboard()

    def get_leaderboard(self):
        return self.cls.leaderboard().reset_index().to_dict(orient="records")

    def predict(self, input_df):
        return {"predictions": self.cls.predict(input_df).tolist(), "probabilities": self.cls.predict_proba(input_df).tolist()}

    def export(self, path: str = "./models_storage/autosklearn_model.pkl"):
        joblib.dump(self.cls, path)
        return path''',
            "service_wiring_code": '''# Dockerfile note for services/e2-training-service:
# FROM python:3.10-slim
# RUN apt-get update && apt-get install -y build-essential swig
# RUN pip install auto-sklearn''',
            "dependencies_cli": "docker build -t emsi-autosklearn-worker ./06_autosklearn_project"
        }
    },
    "07_tabpfn": {
        "emsi_integration": {
            "target_service": "services/e2-training-service (Small Data / Cold-Start Fast Track)",
            "when_to_use": [
                "Small-to-medium tabular datasets (N <= 10,000 rows, P <= 500 columns) such as medical/HR/startup datasets.",
                "Interactive user sessions in `e4-studio-service` demanding near-instant baseline results (< 1s fit).",
                "Zero hyperparameter budget where cold-start AutoML loops would waste minutes."
            ],
            "when_to_avoid": [
                "Large datasets (N > 10,000 rows or > 500 features) — attention scales O(N^2) with context length (use AutoGluon or FLAML).",
                "Ultra-low latency (< 2ms) CPU production endpoints without GPU."
            ],
            "catalog_entry_code": '''# Add to MODELS_CATALOG in services/e2-training-service/app/main.py
{
    "id": "automl_tabpfn",
    "version": "2.0",
    "family": "tabular_foundation_model",
    "label": "TabPFN Zero-Shot Transformer",
    "task": ["classification", "regression"],
    "modality": "tabular",
    "params_schema": {
        "type": "object",
        "properties": {
            "N_ensemble_configurations": {"type": "integer", "default": 8, "minimum": 1, "maximum": 32},
            "device": {"type": "string", "default": "cpu", "enum": ["cpu", "cuda"]}
        }
    },
    "dependencies": ["tabpfn>=2.0.0", "torch>=2.4.0"],
    "determinism": "exact",
    "deep_learning": True
}''',
            "adapter_code": '''# Create services/e2-training-service/app/adapters/tabpfn_adapter.py
from tabpfn import TabPFNClassifier
import pandas as pd

class TabPFNAdapter:
    def __init__(self, device: str = "cpu", n_ensembles: int = 8):
        self.model = TabPFNClassifier(device=device, N_ensemble_configurations=n_ensembles)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        if len(X_train) > 10000:
            raise ValueError("TabPFN context limit exceeded (max 10,000 rows). Route to AutoGluon/FLAML.")
        self.model.fit(X_train, y_train) # 0.00s gradient training
        return [{"model": "TabPFN_v2_Foundation", "fit_time_s": 0.0, "status": "CONTEXT_LOADED"}]

    def predict(self, input_df: pd.DataFrame):
        return {
            "predictions": self.model.predict(input_df).tolist(),
            "probabilities": self.model.predict_proba(input_df).tolist()
        }''',
            "service_wiring_code": '''# Automatic dataset-size router in services/e2-training-service/app/main.py:
if len(df) <= 5000 and df.shape[1] <= 100 and hardware.gpu_available:
    adapter = TabPFNAdapter(device="cuda")  # Instant 0s fit
else:
    adapter = FLAMLAdapter(time_budget=60)  # Scalable GBDT search''',
            "dependencies_cli": "pip install tabpfn torch"
        }
    },
    "08_agentic_automl": {
        "emsi_integration": {
            "target_service": "services/e3-assistant-service (plans) & services/e2-training-service (trains)",
            "when_to_use": [
                "Turning a goal and column descriptions into a training plan the user can review.",
                "Explaining why each round of models and settings was proposed."
            ],
            "when_to_avoid": [
                "When results must be identical on every run: LLM output can vary.",
                "When no LLM is available, or when a plain search (such as FLAML) is enough."
            ],
            "catalog_entry_code": '''# PROPOSAL: this is not in services/ yet.
# The LLM returns only this JSON. It never writes or runs code (E3 rule).
{
    "rationale": "why these candidates",
    "candidates": [
        {"model": "random_forest", "params": {"n_estimators": 200, "max_depth": 8}}
    ]
}''',
            "adapter_code": '''# PROPOSAL: this is not in services/ yet.
# 1. E3 asks the LLM for a JSON plan and validates it against an allowed list
#    of models and limited settings (invalid plans are repaired or rejected).
# 2. The user approves the plan and its budget in E4.
# 3. E2 trains the approved candidates with fixed code and cross-validation.
# 4. E3 receives validation scores only (never test scores) and can propose
#    another round, up to the approved limit.''',
            "service_wiring_code": '''# PROPOSAL: this is not in services/ yet.
# plan = e3.propose_plan(profile, limits)   # validated JSON
# approval = e4.request_approval(plan)      # user decision
# result = e2.train(plan, approval)         # fixed training code''',
            "dependencies_cli": "Uses the existing E3 LLM client; training libraries stay in E2"
        }
    }
}


LIBRARY_SCHEMA_DATA = {
    "01_autogluon": {
        "architecture_summary": "AutoGluon organizes training around a self-contained TabularPredictor object that routes raw DataFrames through automated type-inference preprocessing, trains K-fold bagged families across stack layers L1->L2, and serializes an inspectable directory tree of predictors.",
        "architecture_flow": [
            {
                "stage": 1,
                "category": "Core API & Classes",
                "role_badge": "1. DATA CONTAINER",
                "module_name": "TabularDataset",
                "purpose": "Pandas DataFrame wrapper that preserves schema metadata, handles train/test loading from CSV/Parquet, and feeds row-level feature typing.",
                "input_contract": "CSV / Parquet / pandas.DataFrame",
                "output_contract": "Validated TabularDataset + Label Series"
            },
            {
                "stage": 2,
                "category": "Internal Engine & Search",
                "role_badge": "2. FEATURE PIPELINE",
                "module_name": "AutoMLPipelineFeatureGenerator",
                "purpose": "Infers dtypes (numeric, category, text n-grams, datetime), drops useless/ID columns, fills NaNs, and fits leak-free transformers per fold.",
                "input_contract": "Raw X DataFrame",
                "output_contract": "Numeric/Encoded Feature Matrix + Drop Log"
            },
            {
                "stage": 3,
                "category": "Core API & Classes",
                "role_badge": "3. PREDICTOR CORE",
                "module_name": "TabularPredictor",
                "purpose": "Top-level orchestrator managing problem_type detection, eval_metric selection, time_limit allocation across folds, and model persistence.",
                "input_contract": "label, eval_metric, presets, time_limit",
                "output_contract": "Trained Model Registry + Leaderboard"
            },
            {
                "stage": 4,
                "category": "Internal Engine & Search",
                "role_badge": "4. MULTI-LAYER STACKER",
                "role_badge_short": "STACKER",
                "module_name": "StackerEnsembleModel (L1 -> L2)",
                "purpose": "Trains K-fold BaggedEnsembleModel children (CatBoost, LightGBM, NeuralNetFastAI, RF), collects out-of-fold probabilities, and fits Greedy WeightedEnsemble_L2.",
                "input_contract": "OOF Probability Matrix + Original X",
                "output_contract": "Optimal Weight Vector + OOF Stacker"
            },
            {
                "stage": 5,
                "category": "Artifacts & Storage",
                "role_badge": "5. ARTIFACT BUNDLE",
                "module_name": "agModels/ + ONNX Export",
                "purpose": "Stores predictor.pkl, learner.pkl, individual model pickle folders, and optional ONNX computation graphs for fast C++/Go serving.",
                "input_contract": "Trained Stacker Graph",
                "output_contract": "AutogluonModels/ + model.onnx"
            }
        ],
        "elements_catalog": [
            {
                "element": "TabularPredictor",
                "category": "Core API & Classes",
                "type_badge": "CLASS",
                "what_it_is_for": "Primary user-facing entry point for training, evaluating, ensembling, explaining, and serving tabular AutoML models.",
                "how_it_works": "Manages TabularLearner and AbstractTrainer instances; coordinates cross-validation folds and saves every sub-model to disk inside `path`.",
                "code_usage": "predictor = TabularPredictor(label='churn', eval_metric='roc_auc').fit(train_df, presets='medium_quality')",
                "emsi_mapping": "e2-training-service (autogluon_adapter.py)"
            },
            {
                "element": "TabularDataset",
                "category": "Core API & Classes",
                "type_badge": "CLASS",
                "what_it_is_for": "Thin Pandas DataFrame subclass used to load tabular datasets consistently while retaining column metadata during splits.",
                "how_it_works": "Accepts file paths or existing DataFrames and forwards directly to Pandas operations without altering memory layout.",
                "code_usage": "train_data = TabularDataset('telco_churn.csv')",
                "emsi_mapping": "e1-data-service -> e2 dataset loader"
            },
            {
                "element": "AutoMLPipelineFeatureGenerator",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Automatic type inference and leak-free preprocessing engine (replaces manual ColumnTransformer boilerplate).",
                "how_it_works": "Detects constant ID columns (like customer_id), creates categorical encodings, extracts date cyclic terms, and tracks special types.",
                "code_usage": "fg = AutoMLPipelineFeatureGenerator(); X_clean = fg.fit_transform(X_train)",
                "emsi_mapping": "e2 Stage 1 preprocessing trace"
            },
            {
                "element": "BaggedEnsembleModel",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Wraps any single base estimator (e.g., CatBoost, LightGBM) across K stratified folds to generate leak-free Out-of-Fold (OOF) predictions.",
                "how_it_works": "Trains num_bag_folds copies on K-1 folds, predicts on the held-out fold, and averages fold probabilities at inference time.",
                "code_usage": "TabularPredictor(...).fit(df, num_bag_folds=5)",
                "emsi_mapping": "e2 Layer-1 OOF validation stage"
            },
            {
                "element": "WeightedEnsembleModel (L2)",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Applies Caruana greedy forward selection over L1 OOF probability vectors to pick non-negative ensemble weights that maximize eval_metric.",
                "how_it_works": "Iteratively adds whichever base model yields the largest validation improvement until weights sum to 1.0, pruning zero-weight models.",
                "code_usage": "best_model = predictor.model_best  # -> 'WeightedEnsemble_L2'",
                "emsi_mapping": "e2 champion selection + /experiments/compare"
            },
            {
                "element": "predictor.leaderboard()",
                "category": "Core API & Classes",
                "type_badge": "METHOD",
                "what_it_is_for": "Audits every trained and stacked candidate with score_val, score_test, fit_time, pred_time_val, and stack_level.",
                "how_it_works": "Reads trainer metadata JSON/pickles and computes marginal inference latency vs validation gain across all models.",
                "code_usage": "lb = predictor.leaderboard(test_data, extra_info=True)",
                "emsi_mapping": "e4 Workflow Studio leaderboard table"
            },
            {
                "element": "presets & time_limit",
                "category": "Hyperparameters & Knobs",
                "type_badge": "CONFIG",
                "what_it_is_for": "High-level compute contract controlling bagging depth, stack layers, and wall-clock training budget.",
                "how_it_works": "best_quality enables 8-fold bagging + multi-layer stacking; medium_quality reduces disk footprint for CPU microservices.",
                "code_usage": "predictor.fit(df, presets='best_quality', time_limit=300)",
                "emsi_mapping": "e2 MODELS_CATALOG params_schema"
            },
            {
                "element": "AutogluonModels/ & compile()",
                "category": "Artifacts & Storage",
                "type_badge": "ARTIFACT",
                "what_it_is_for": "Hierarchical artifact directory storing serialized models, or predictor.compile() / ONNX export for 1-5ms C++ runtime serving.",
                "how_it_works": "Compiles native tree models via ONNX/Treelite to eliminate Python framework overhead during high-QPS inference.",
                "code_usage": "predictor = TabularPredictor.load('AutogluonModels/ag-prod/')",
                "emsi_mapping": "e2 /models/registry & /inference/predict"
            }
        ],
        "parameters_schema": [
            {"param": "label", "type": "str", "default": "Required", "allowed": "Any column name in train_data", "purpose": "Target column name used to infer problem_type (binary, multiclass, regression)."},
            {"param": "eval_metric", "type": "str", "default": "auto", "allowed": "'roc_auc', 'f1', 'log_loss', 'rmse', 'r2'", "purpose": "Objective optimized during Caruana ensemble weighting and early stopping."},
            {"param": "presets", "type": "str", "default": "'medium_quality'", "allowed": "'best_quality', 'high_quality', 'good_quality', 'medium_quality', 'optimize_for_deployment'", "purpose": "Controls K-fold bagging, L1->L2 stack levels, and disk pruning of unused models."},
            {"param": "time_limit", "type": "int | None", "default": "None", "allowed": "Seconds (> 10)", "purpose": "Wall-clock budget across all fold fits and ensemble optimization."},
            {"param": "num_bag_folds", "type": "int", "default": "0 (5 in presets)", "allowed": "0 or 2..10", "purpose": "Enables K-fold OOF bagging to feed stacker meta-features without leakage."},
            {"param": "excluded_model_types", "type": "list[str]", "default": "[]", "allowed": "['KNN', 'NN_TORCH', 'FASTAI', 'CAT', 'GBM', 'XGB', 'RF']", "purpose": "Prunes memory-heavy or slow families (e.g., KNN) before search starts."}
        ],
        "project_files_schema": [
            {"file_path": "01_autogluon_project/dataset.py", "role": "Data generator", "exports": "generate_churn_dataset()", "description": "Creates the synthetic dataset."},
            {"file_path": "01_autogluon_project/adapter.py", "role": "Lab adapter", "exports": "Adapter", "description": "Trains the library and collects its real evidence."},
            {"file_path": "01_autogluon_project/controls.json", "role": "Settings", "exports": "JSON", "description": "The settings you can change, with their limits."},
            {"file_path": "01_autogluon_project/train.py", "role": "Command line", "exports": "Script", "description": "Starts a real run in the lab."},
            {"file_path": "01_autogluon_project/predict.py", "role": "Command line", "exports": "Script", "description": "Makes a prediction with a saved model from a run."},
            {"file_path": "01_autogluon_project/MANUAL.md", "role": "Guide", "exports": "Markdown", "description": "How the library works, and experiments to try."},
        ]
    },
    "02_flaml": {
        "architecture_summary": "FLAML wraps scikit-learn, LightGBM, XGBoost, and CatBoost inside a single AutoML estimator powered by BlendSearch + CFO, prioritizing low-cost configurations before allocating wall-clock budget to expensive models.",
        "architecture_flow": [
            {
                "stage": 1,
                "category": "Core API & Classes",
                "role_badge": "1. TASK ANALYZER",
                "module_name": "AutoML.fit(task, metric)",
                "purpose": "Validates DataFrame/ndarray shapes, infers objective function, and sets up CV or holdout splitter under time_budget.",
                "input_contract": "X_train, y_train, time_budget, metric",
                "output_contract": "Initialized SearchBudget & Split State"
            },
            {
                "stage": 2,
                "category": "Internal Engine & Search",
                "role_badge": "2. COST-FRUGAL ENGINE",
                "module_name": "BlendSearch + CFO",
                "purpose": "Combines global Optuna/TPE-style branching with Frugal Optimization along low-cost dimensions (small n_estimators/max_depth first).",
                "input_contract": "Search Space + Time Remaining",
                "output_contract": "Next (Estimator, Hyperparams) Proposal"
            },
            {
                "stage": 3,
                "category": "Internal Engine & Search",
                "role_badge": "3. ESTIMATOR ADAPTERS",
                "role_badge_short": "ADAPTERS",
                "module_name": "LGBM / XGBoost / RF / ExtraTree",
                "purpose": "Wraps candidate learners with standardized cost_related_hyperparameters and wall-clock time-per-trial telemetry.",
                "input_contract": "Hyperparameter Config + Fold Split",
                "output_contract": "val_loss, elapsed_wall_time"
            },
            {
                "stage": 4,
                "category": "Hyperparameters & Knobs",
                "role_badge": "4. INCUMBENT TRACKER",
                "module_name": "best_estimator / best_config",
                "purpose": "Replaces incumbent only when normalized error improvement per second of compute (ECI) beats prior trials; prunes high-cost stalls.",
                "input_contract": "Trial Telemetry (loss, wall_clock)",
                "output_contract": "Best Estimator Config Dictionary"
            },
            {
                "stage": 5,
                "category": "Artifacts & Storage",
                "role_badge": "5. LIGHTWEIGHT EXPORT",
                "module_name": "flaml_automl.pkl / ONNX",
                "purpose": "Serializes the single winning model pipeline (~15MB Joblib/Pickle) with zero search overhead at inference time.",
                "input_contract": "Refitted Final Model",
                "output_contract": "Portable .pkl / ONNX Artifact"
            }
        ],
        "elements_catalog": [
            {
                "element": "flaml.AutoML",
                "category": "Core API & Classes",
                "type_badge": "CLASS",
                "what_it_is_for": "Primary sklearn-compatible AutoML orchestrator enforcing strict CPU time_budget and memory guardrails.",
                "how_it_works": "Coordinates estimator selection and hyperparameter search loops via tune.run(), stopping cleanly at time_budget seconds.",
                "code_usage": "automl = AutoML(); automl.fit(X_train, y_train, task='classification', time_budget=30)",
                "emsi_mapping": "e2-training-service (flaml_adapter.py)"
            },
            {
                "element": "BlendSearch",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Hybrid global+local HPO engine designed to converge on strong models in tight time budgets (< 60s) without burning CPU on bad deep configs.",
                "how_it_works": "Runs multiple CFO local search threads guided by Expected Cost Improvement (ECI = loss reduction / eval_time).",
                "code_usage": "automl.fit(X_train, y_train, time_budget=30, use_spark=False)",
                "emsi_mapping": "e2 Stage 3 frugal trial loop"
            },
            {
                "element": "CFO (Cost-Frugal Optimization)",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Randomized direct search starting from safe, ultra-fast defaults and expanding step size only when validation loss improves.",
                "how_it_works": "Treats cost-related dimensions (n_estimators, num_leaves) differently from hyperparameters so slow configs wait until proven worthwhile.",
                "code_usage": "# Invoked internally inside BlendSearch for each estimator family",
                "emsi_mapping": "e2 CPU cost guardrail enforcement"
            },
            {
                "element": "SKLearnEstimator Registry",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Normalized interface wrapping LightGBM, XGBoost, CatBoost, RandomForest, ExtraTrees, and LRL1 regression models.",
                "how_it_works": "Provides uniform search spaces (init_config, search_space) and cost estimators so BlendSearch can compare speed across families.",
                "code_usage": "automl.fit(X, y, estimator_list=['lgbm', 'xgboost', 'rf'])",
                "emsi_mapping": "e2 Stage 2 estimator pool"
            },
            {
                "element": "automl.best_estimator & best_config",
                "category": "Core API & Classes",
                "type_badge": "METHOD",
                "what_it_is_for": "Exposes the exact winning family name and hyperparameter dictionary discovered during search for clean auditing and logging.",
                "how_it_works": "Returns plain JSON-serializable Python primitives suitable for MLflow or EMSI e2 experiment registries.",
                "code_usage": "print(automl.best_estimator, automl.best_config, automl.best_loss)",
                "emsi_mapping": "e2 /experiments/compare metadata"
            },
            {
                "element": "time_budget & metric",
                "category": "Hyperparameters & Knobs",
                "type_badge": "CONFIG",
                "what_it_is_for": "Hard SLA contract guaranteeing training finishes inside the exact budget even on restricted CPU containers.",
                "how_it_works": "Tracks remaining budget after every CV fold; triggers early abort on sluggish learners like CatBoost if budget < headroom.",
                "code_usage": "automl.fit(X, y, time_budget=30, metric='roc_auc', eval_method='cv', n_splits=5)",
                "emsi_mapping": "e2 /tuning/studies/{id} config"
            },
            {
                "element": "best_config_per_estimator",
                "category": "Hyperparameters & Knobs",
                "type_badge": "METHOD",
                "what_it_is_for": "Returns the highest-scoring hyperparameter set found for every single estimator tested, plus incumbent scores per family.",
                "how_it_works": "Tracks best trial loss per learner name throughout BlendSearch execution.",
                "code_usage": "per_model = automl.best_config_per_estimator",
                "emsi_mapping": "e4 Studio multi-model leaderboard"
            },
            {
                "element": "pickle / joblib Artifact",
                "category": "Artifacts & Storage",
                "type_badge": "ARTIFACT",
                "what_it_is_for": "Serializes the fitted single model or full AutoML object into a tiny (~5-20MB) Python file for CPU REST scoring.",
                "how_it_works": "joblib.dump(automl.model.estimator) stores only the refitted champion without keeping search trial history.",
                "code_usage": "joblib.dump(automl.model.estimator, 'flaml_loan_model.pkl')",
                "emsi_mapping": "e2 /inference/predict (10-20ms CPU)"
            }
        ],
        "parameters_schema": [
            {"param": "time_budget", "type": "int", "default": "60", "allowed": "Seconds (> 5)", "purpose": "Strict wall-clock limit across entire BlendSearch exploration + refit."},
            {"param": "task", "type": "str", "default": "'classification'", "allowed": "'classification', 'regression', 'ts_forecast', 'nlp'", "purpose": "Selects compatible estimator pool and loss transformations."},
            {"param": "metric", "type": "str", "default": "'auto'", "allowed": "'roc_auc', 'accuracy', 'f1', 'log_loss', 'r2', 'rmse'", "purpose": "Validation loss minimized by BlendSearch trials."},
            {"param": "estimator_list", "type": "list[str] | 'auto'", "default": "'auto'", "allowed": "['lgbm', 'xgboost', 'xgb_limitdepth', 'rf', 'extra_tree', 'catboost', 'lrl1']", "purpose": "Restricts candidate pool to approved lightweight families."},
            {"param": "eval_method", "type": "str", "default": "'auto'", "allowed": "'cv', 'holdout', 'auto'", "purpose": "Chooses cross-validation (n_splits) vs holdout validation based on dataset size."},
            {"param": "ensemble", "type": "bool", "default": "False", "allowed": "True / False", "purpose": "Optional final stacking step (kept False for sub-20ms single-model serving)."}
        ],
        "project_files_schema": [
            {"file_path": "02_flaml_project/dataset.py", "role": "Data generator", "exports": "generate_loan_dataset()", "description": "Creates the synthetic dataset."},
            {"file_path": "02_flaml_project/adapter.py", "role": "Lab adapter", "exports": "Adapter", "description": "Trains the library and collects its real evidence."},
            {"file_path": "02_flaml_project/controls.json", "role": "Settings", "exports": "JSON", "description": "The settings you can change, with their limits."},
            {"file_path": "02_flaml_project/train.py", "role": "Command line", "exports": "Script", "description": "Starts a real run in the lab."},
            {"file_path": "02_flaml_project/predict.py", "role": "Command line", "exports": "Script", "description": "Makes a prediction with a saved model from a run."},
            {"file_path": "02_flaml_project/MANUAL.md", "role": "Guide", "exports": "Markdown", "description": "How the library works, and experiments to try."},
        ]
    },
    "03_h2o_automl": {
        "architecture_summary": "H2O AutoML operates on a client-server JVM engine where Python sends REST/RPC commands to an in-memory distributed H2OFrame cluster, runs fixed random grids + SuperLearner Stacked Ensembles, and compiles pure-Java/C++ MOJO zips for <1ms non-Python serving.",
        "architecture_flow": [
            {
                "stage": 1,
                "category": "Core API & Classes",
                "role_badge": "1. JVM CLUSTER",
                "module_name": "h2o.init() + H2OFrame",
                "purpose": "Starts local/distributed JVM memory pool and uploads compressed columnar H2OFrames (zero Python RAM holding trees).",
                "input_contract": "Pandas/CSV + max_mem_size",
                "output_contract": "Columnar H2OFrame Pointer in JVM"
            },
            {
                "stage": 2,
                "category": "Core API & Classes",
                "role_badge": "2. AUTOML DRIVER",
                "module_name": "H2OAutoML(max_models)",
                "purpose": "Schedules deterministic phase sequence: XGBoost -> GLM -> DRF/XRT -> GBM grids -> DeepLearning under max_runtime_secs.",
                "input_contract": "x, y, training_frame, balance_classes",
                "output_contract": "Scheduled JVM Training Queue"
            },
            {
                "stage": 3,
                "category": "Internal Engine & Search",
                "role_badge": "3. DISTRIBUTED GRIDS",
                "module_name": "GBM / DRF / GLM / XGB RandomGrid",
                "purpose": "Executes parallel histogram trees and regularized GLMs directly inside multi-threaded Java nodes.",
                "input_contract": "H2OFrame + CV Fold Column",
                "output_contract": "5-Fold CV Holdout Predictions"
            },
            {
                "stage": 4,
                "category": "Internal Engine & Search",
                "role_badge": "4. SUPERLEARNER",
                "module_name": "StackedEnsemble_AllModels / BestOfFamily",
                "purpose": "Trains non-negative GLM meta-learner over CV predictions from diverse model families.",
                "input_contract": "Base Model Level-1 Holdout Frames",
                "output_contract": "H2O Leaderboard Ranked by AUC"
            },
            {
                "stage": 5,
                "category": "Artifacts & Storage",
                "role_badge": "5. BINARY MOJO",
                "module_name": "download_mojo() -> model.zip",
                "purpose": "Compiles tree splits/GLM weights into a standalone Model Object, Optimized (MOJO) scoring zip runnable in pure Java/C++ at <1ms.",
                "input_contract": "aml.leader",
                "output_contract": "mojo.zip + h2o-genmodel.jar"
            }
        ],
        "elements_catalog": [
            {
                "element": "h2o.init()",
                "category": "Core API & Classes",
                "type_badge": "METHOD",
                "what_it_is_for": "Boots or connects to the H2O JVM cluster allocating CPU threads and Java heap memory for distributed tabular training.",
                "how_it_works": "Spawns local JVM subprocess on port 54321 (or connects to remote K8s cluster) over HTTP REST API.",
                "code_usage": "h2o.init(max_mem_size='4G', nthreads=-1)",
                "emsi_mapping": "e2 worker startup / JVM sidecar"
            },
            {
                "element": "H2OFrame",
                "category": "Core API & Classes",
                "type_badge": "CLASS",
                "what_it_is_for": "Distributed, gzip-compressed columnar table residing inside JVM heap rather than Python interpreter memory.",
                "how_it_works": "Converts categorical strings into Factor enums (.asfactor()) required for binary target classification.",
                "code_usage": "hf = h2o.H2OFrame(df); hf['attrition'] = hf['attrition'].asfactor()",
                "emsi_mapping": "e1 -> e2 tabular frame bridge"
            },
            {
                "element": "H2OAutoML",
                "category": "Core API & Classes",
                "type_badge": "CLASS",
                "what_it_is_for": "Automated JVM tournament trainer evaluating diverse model families plus two StackedEnsemble meta-learners.",
                "how_it_works": "Runs pre-tuned default models followed by RandomDiscrete Cartesian hyperparameter grids and cross-validated ensembles.",
                "code_usage": "aml = H2OAutoML(max_models=15, seed=42); aml.train(x=features, y=target, training_frame=hf)",
                "emsi_mapping": "e2-training-service (h2o_adapter.py)"
            },
            {
                "element": "StackedEnsemble (AllModels & BestOfFamily)",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Constructs meta-ensembles from cross-validated base models: BestOfFamily prioritizes inference latency while AllModels maximizes accuracy.",
                "how_it_works": "Uses an H2O GLM metalearner with non-negative constraints over level-one cross-validation holdout predictions.",
                "code_usage": "leader = aml.leader  # BestOfFamily or AllModels",
                "emsi_mapping": "e2 SLA latency vs accuracy switch"
            },
            {
                "element": "RandomDiscrete Hyperparameter Grid",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Randomly samples GBM/XGBoost/DeepLearning configurations with metric-based early stopping criteria.",
                "how_it_works": "Monitors stopping_metric over stopping_rounds to terminate unpromising grids early.",
                "code_usage": "# Managed automatically by H2OAutoML Phase 2",
                "emsi_mapping": "e2 Stage 2-3 search trace"
            },
            {
                "element": "aml.leaderboard",
                "category": "Core API & Classes",
                "type_badge": "METHOD",
                "what_it_is_for": "Tabular leaderboard reporting auc, logloss, aucpr, mean_per_class_error, and scoring time across all JVM models.",
                "how_it_works": "Queries the JVM REST endpoint /3/AutoML for cross-validation metrics.",
                "code_usage": "lb_df = aml.leaderboard.as_data_frame()",
                "emsi_mapping": "e4 Workflow Studio compare view"
            },
            {
                "element": "balance_classes & exclude_algos",
                "category": "Hyperparameters & Knobs",
                "type_badge": "CONFIG",
                "what_it_is_for": "Controls class-imbalance oversampling and allows disabling heavy DeepLearning grids when targeting <1ms MOJO latency.",
                "how_it_works": "Oversamples minority rows during tree split calculation; exclude_algos=['DeepLearning'] removes slow dense layers.",
                "code_usage": "H2OAutoML(max_models=12, balance_classes=True, exclude_algos=['DeepLearning'])",
                "emsi_mapping": "e2 MODELS_CATALOG params_schema"
            },
            {
                "element": "download_mojo() & h2o-genmodel.jar",
                "category": "Artifacts & Storage",
                "type_badge": "ARTIFACT",
                "what_it_is_for": "Exports zero-Python compressed MOJO artifact executing single-row predictions in < 1 ms inside Java Spring Boot or C++ gateways.",
                "how_it_works": "Serializes exact tree node arrays & feature domains into binary zip read by EasyPredictModelWrapper.",
                "code_usage": "mojo_path = aml.leader.download_mojo(path='./artifacts/', get_genmodel_jar=True)",
                "emsi_mapping": "e2 export target for non-Python SLAs"
            }
        ],
        "parameters_schema": [
            {"param": "max_models", "type": "int", "default": "None", "allowed": "1..200 (typically 10-20)", "purpose": "Caps number of base models trained before StackedEnsemble construction."},
            {"param": "max_runtime_secs", "type": "int", "default": "3600", "allowed": "Seconds (> 30)", "purpose": "Wall-clock cutoff across JVM random grids and SuperLearner fits."},
            {"param": "exclude_algos", "type": "list[str]", "default": "None", "allowed": "['GLM', 'DRF', 'GBM', 'XGBoost', 'DeepLearning', 'StackedEnsemble']", "purpose": "Prunes heavy families (e.g., DeepLearning) to keep MOJO bundle small & <1ms."},
            {"param": "nfolds", "type": "int", "default": "5", "allowed": "-1 (auto), 0, or 2..10", "purpose": "Cross-validation folds required to produce unbiased holdouts for stacking."},
            {"param": "balance_classes", "type": "bool", "default": "False", "allowed": "True / False", "purpose": "Oversamples rare classes (e.g., HR attrition minority) before tree training."},
            {"param": "sort_metric", "type": "str", "default": "'AUTO'", "allowed": "'AUC', 'logloss', 'AUCPR', 'RMSE', 'MAE'", "purpose": "Leaderboard ranking metric governing aml.leader selection."}
        ],
        "project_files_schema": [
            {"file_path": "03_h2o_automl_project/dataset.py", "role": "Data generator", "exports": "generate_attrition_dataset()", "description": "Creates the synthetic dataset."},
            {"file_path": "03_h2o_automl_project/adapter.py", "role": "Lab adapter", "exports": "Adapter", "description": "Trains the library and collects its real evidence."},
            {"file_path": "03_h2o_automl_project/controls.json", "role": "Settings", "exports": "JSON", "description": "The settings you can change, with their limits."},
            {"file_path": "03_h2o_automl_project/train.py", "role": "Command line", "exports": "Script", "description": "Starts a real run in the lab."},
            {"file_path": "03_h2o_automl_project/predict.py", "role": "Command line", "exports": "Script", "description": "Makes a prediction with a saved model from a run."},
            {"file_path": "03_h2o_automl_project/MANUAL.md", "role": "Guide", "exports": "Markdown", "description": "How the library works, and experiments to try."},
        ]
    },
    "04_pycaret": {
        "architecture_summary": "PyCaret implements an opinionated functional-MLOps experiment pipeline centered on setup(), compare_models(), tune_model(), and finalize_model(), uniting preprocessing, Optuna tuning, SHAP plots, and MLflow logging into one reproducible Pipeline .pkl.",
        "architecture_flow": [
            {
                "stage": 1,
                "category": "Core API & Classes",
                "role_badge": "1. EXPERIMENT SETUP",
                "module_name": "ClassificationExperiment.setup()",
                "purpose": "Inspects schema, creates stratified train/test split, builds sklearn Preprocessing Pipeline, and starts optional MLflow run.",
                "input_contract": "Raw DataFrame + target + session_id",
                "output_contract": "Fit Preprocessing Pipeline + Holdout Split"
            },
            {
                "stage": 2,
                "category": "Internal Engine & Search",
                "role_badge": "2. K-FOLD TOURNAMENT",
                "module_name": "compare_models(sort='AUC')",
                "purpose": "Evaluates 15+ baseline classifiers uniformly across K-fold CV and renders sorted comparison leaderboard.",
                "input_contract": "Preprocessed X_train + fold=10",
                "output_contract": "Ranked Top-N Baseline Models"
            },
            {
                "stage": 3,
                "category": "Internal Engine & Search",
                "role_badge": "3. OPTUNA TUNER",
                "module_name": "tune_model(search_library='optuna')",
                "purpose": "Optimizes hyperparameters of the tournament winner with Tree-structured Parzen Estimator (TPE) Bayesian sampling.",
                "input_contract": "Base Estimator + Parameter Grid",
                "output_contract": "Tuned Estimator + CV Uplift"
            },
            {
                "stage": 4,
                "category": "Core API & Classes",
                "role_badge": "4. INTERPRET & BLEND",
                "module_name": "interpret_model() / blend_models()",
                "purpose": "Generates SHAP summary explanations for tree/linear models and optional soft-voting ensemble blending.",
                "input_contract": "Tuned Estimator(s)",
                "output_contract": "SHAP Explanations + Blended Pipeline"
            },
            {
                "stage": 5,
                "category": "Artifacts & Storage",
                "role_badge": "5. FINALIZE & SAVE",
                "module_name": "finalize_model() -> save_model()",
                "purpose": "Refits preprocessing + tuned champion on 100% of available data and pickles unified sklearn Pipeline (.pkl).",
                "input_contract": "Verified Tuned Model",
                "output_contract": "pycaret_pipeline.pkl + MLflow Registry"
            }
        ],
        "elements_catalog": [
            {
                "element": "ClassificationExperiment (OOP API)",
                "category": "Core API & Classes",
                "type_badge": "CLASS",
                "what_it_is_for": "Thread-safe Object-Oriented experiment manager allowing independent parallel training jobs in web backends without global state collisions.",
                "how_it_works": "Encapsulates dataset, transformations, CV splitter, and MLflow experiment ID inside one isolated instance.",
                "code_usage": "exp = ClassificationExperiment(); exp.setup(df, target='heart_disease', session_id=42)",
                "emsi_mapping": "e2-training-service (pycaret_adapter.py)"
            },
            {
                "element": "exp.setup()",
                "category": "Core API & Classes",
                "type_badge": "METHOD",
                "what_it_is_for": "Builds the automatic imputation, One-Hot/Ordinal encoding, normalization, and feature selection sklearn pipeline.",
                "how_it_works": "Constructs an internal Pipeline saved alongside the estimator so inference inputs never suffer train/serve skew.",
                "code_usage": "exp.setup(df, target='heart_disease', normalize=True, log_experiment=True)",
                "emsi_mapping": "e1 -> e2 schema normalization"
            },
            {
                "element": "exp.compare_models()",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Runs a standardized 10-fold CV benchmark across 15+ scikit-learn/GBDT algorithms sorted by any target metric.",
                "how_it_works": "Trains LightGBM, CatBoost, ExtraTrees, LogisticRegression, NaiveBayes, etc. using identical CV splits.",
                "code_usage": "top_models = exp.compare_models(sort='AUC', n_select=3)",
                "emsi_mapping": "e2 baseline tournament benchmark"
            },
            {
                "element": "exp.tune_model()",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Executes Bayesian (Optuna) or Random grid optimization on the winning estimator's hyperparameter space.",
                "how_it_works": "Samples hyperparameter configurations and reverts automatically to the untuned model if choose_better=True fails to beat baseline.",
                "code_usage": "tuned = exp.tune_model(best, search_library='optuna', optimize='AUC', choose_better=True)",
                "emsi_mapping": "e2 /tuning/studies/{id}"
            },
            {
                "element": "exp.interpret_model()",
                "category": "Core API & Classes",
                "type_badge": "METHOD",
                "what_it_is_for": "Computes global and local SHAP feature attributions directly on tree models for medical/audit explainability.",
                "how_it_works": "Wraps shap.TreeExplainer over transformed features inside the experiment context.",
                "code_usage": "exp.interpret_model(tuned, plot='summary')",
                "emsi_mapping": "e3-assistant-service XAI rationales"
            },
            {
                "element": "exp.finalize_model()",
                "category": "Core API & Classes",
                "type_badge": "METHOD",
                "what_it_is_for": "Re-trains the winning transformer+estimator pipeline on 100% of train+holdout rows prior to production export.",
                "how_it_works": "Unlocks full sample utilization while keeping CV-validated hyperparameters fixed.",
                "code_usage": "final_pipe = exp.finalize_model(tuned)",
                "emsi_mapping": "e2 final artifact promotion"
            },
            {
                "element": "log_experiment & fold",
                "category": "Hyperparameters & Knobs",
                "type_badge": "CONFIG",
                "what_it_is_for": "Enables automatic MLflow tracking (params, CV metrics, plots, artifacts) and controls cross-validation depth.",
                "how_it_works": "Connects to local or remote MLflow tracking URI inside setup().",
                "code_usage": "exp.setup(df, target='y', fold=5, log_experiment=True, experiment_name='cardio')",
                "emsi_mapping": "e2 experiment tracking server"
            },
            {
                "element": "save_model() & predict_model()",
                "category": "Artifacts & Storage",
                "type_badge": "ARTIFACT",
                "what_it_is_for": "Bundles both the preprocessing transformer and classifier into a single .pkl file scored identically via predict_model().",
                "how_it_works": "Accepts raw unencoded DataFrames at inference time and returns prediction_label + prediction_score.",
                "code_usage": "exp.save_model(final_pipe, 'cardio_pipeline'); exp.predict_model(loaded, data=raw_df)",
                "emsi_mapping": "e2 /models/registry (.pkl artifact)"
            }
        ],
        "parameters_schema": [
            {"param": "target", "type": "str", "default": "Required", "allowed": "Column name in data", "purpose": "Specifies ground truth column for supervised classification or regression."},
            {"param": "session_id", "type": "int", "default": "None (Random)", "allowed": "Any integer (e.g., 42)", "purpose": "Global PRNG seed guaranteeing deterministic CV splits and identical experiment reproduction."},
            {"param": "fold", "type": "int", "default": "10", "allowed": "2..20", "purpose": "Number of StratifiedKFold splits during compare_models and tune_model."},
            {"param": "normalize", "type": "bool", "default": "False", "allowed": "True / False", "purpose": "Adds Z-score scaling step inside the unified sklearn Pipeline."},
            {"param": "log_experiment", "type": "bool | str", "default": "False", "allowed": "True, False, 'mlflow', 'wandb'", "purpose": "Streams parameters, metrics, and model .pkl artifacts into MLOps tracker."},
            {"param": "search_library", "type": "str", "default": "'scikit-learn'", "allowed": "'scikit-learn', 'optuna', 'tune-sklearn'", "purpose": "Selects Bayesian TPE (optuna) vs random search inside tune_model()."}
        ],
        "project_files_schema": [
            {"file_path": "04_pycaret_project/dataset.py", "role": "Data generator", "exports": "generate_cardio_dataset()", "description": "Creates the synthetic dataset."},
            {"file_path": "04_pycaret_project/adapter.py", "role": "Lab adapter", "exports": "Adapter", "description": "Trains the library and collects its real evidence."},
            {"file_path": "04_pycaret_project/controls.json", "role": "Settings", "exports": "JSON", "description": "The settings you can change, with their limits."},
            {"file_path": "04_pycaret_project/train.py", "role": "Command line", "exports": "Script", "description": "Starts a real run in the lab."},
            {"file_path": "04_pycaret_project/predict.py", "role": "Command line", "exports": "Script", "description": "Makes a prediction with a saved model from a run."},
            {"file_path": "04_pycaret_project/MANUAL.md", "role": "Guide", "exports": "Markdown", "description": "How the library works, and experiments to try."},
        ]
    },
    "05_tpot": {
        "architecture_summary": "TPOT applies DEAP evolutionary genetic programming over directed expression trees of scikit-learn preprocessors, feature selectors, and classifiers, pruning complexity via NSGA-II multi-objective selection and exporting standalone human-readable .py Python code.",
        "architecture_flow": [
            {
                "stage": 1,
                "category": "Core API & Classes",
                "role_badge": "1. GP OPERATOR SET",
                "module_name": "TPOTClassifier (Primitive Tree)",
                "purpose": "Defines allowed sklearn transformers (RobustScaler, SelectKBest, PCA) and classifiers as strongly-typed GP tree primitives.",
                "input_contract": "Numeric/One-Hot Features + y",
                "output_contract": "Initial Population of Pipeline Trees"
            },
            {
                "stage": 2,
                "category": "Internal Engine & Search",
                "role_badge": "2. EVOLUTION ENGINE",
                "module_name": "DEAP Mutation & Crossover",
                "purpose": "Applies tree subtree crossover and point mutations (swap scaler, tweak n_estimators, add stacking estimator) each generation.",
                "input_contract": "Parent Pipeline Trees",
                "output_contract": "Mutated Candidate Offspring"
            },
            {
                "stage": 3,
                "category": "Internal Engine & Search",
                "role_badge": "3. PARETO SELECTION",
                "module_name": "NSGA-II Multi-Objective",
                "purpose": "Optimizes two competing objectives simultaneously: maximize CV ROC-AUC while minimizing operator count in the pipeline tree.",
                "input_contract": "(CV_Score, Operator_Count) Pairs",
                "output_contract": "Pareto Frontier of Simple + Accurate Pipelines"
            },
            {
                "stage": 4,
                "category": "Hyperparameters & Knobs",
                "role_badge": "4. BLOAT CONTROL",
                "module_name": "pareto_front_fitted_pipelines_",
                "purpose": "Discards redundant 5-operator chains whenever a clean 2-step pipeline achieves equal or better validation score.",
                "input_contract": "Evaluated Generation History",
                "output_contract": "Single Pareto Champion Pipeline"
            },
            {
                "stage": 5,
                "category": "Artifacts & Storage",
                "role_badge": "5. PYTHON CODEGEN",
                "module_name": "tpot.export('pipeline.py')",
                "purpose": "Generates pure, auditable scikit-learn Python source code requiring ZERO TPOT or DEAP dependency in production.",
                "input_contract": "Winning GP Syntax Tree",
                "output_contract": "Standalone exported_pipeline.py"
            }
        ],
        "elements_catalog": [
            {
                "element": "TPOTClassifier",
                "category": "Core API & Classes",
                "type_badge": "CLASS",
                "what_it_is_for": "Sklearn-compatible evolutionary AutoML optimizer that evolves complete preprocessing + modeling pipelines.",
                "how_it_works": "Maintains a DEAP population evolving over generations, evaluating each pipeline tree via K-fold cross-validation.",
                "code_usage": "tpot = TPOTClassifier(generations=5, population_size=20, scoring='roc_auc'); tpot.fit(X, y)",
                "emsi_mapping": "e2-training-service (tpot_adapter.py)"
            },
            {
                "element": "DEAP Expression Tree",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Tree representation enabling TPOT to combine arbitrary scalers, PCA, SelectPercentile, and ensemble estimators.",
                "how_it_works": "Stores operators as tree nodes with strict typed inputs (DataFrame -> scaled array -> class probabilities).",
                "code_usage": "# Inspect evolved tree via tpot._optimized_pipeline",
                "emsi_mapping": "e4 DAG node mapping reference"
            },
            {
                "element": "NSGA-II Pareto Selection",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Prevents pipeline bloat by penalizing extra preprocessing steps unless they measurably increase cross-validation accuracy.",
                "how_it_works": "Assigns dual fitness tuple (-operator_count, cv_score) and retains only non-dominated individuals between generations.",
                "code_usage": "# Built into TPOT evolutionary survivor selection",
                "emsi_mapping": "e2 complexity pruning rationale"
            },
            {
                "element": "StackingEstimator (Synthesized)",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Allows one classifier inside an evolved tree to append predicted features into a downstream classifier.",
                "how_it_works": "Wraps any classifier as a scikit-learn TransformerMixin via FeatureUnion inside the generated Python script.",
                "code_usage": "# Synthesized inside exported_pipeline.py when multi-stage wins",
                "emsi_mapping": "e4 composite pipeline node"
            },
            {
                "element": "config_dict ('TPOT light' / 'TPOT MDR')",
                "category": "Hyperparameters & Knobs",
                "type_badge": "CONFIG",
                "what_it_is_for": "Customizes which operators & hyperparameter ranges genetic programming is allowed to sample during evolution.",
                "how_it_works": "'TPOT light' restricts pool to fast linear, tree, and scaler operators ideal for tight CPU searches.",
                "code_usage": "TPOTClassifier(generations=5, population_size=20, config_dict='TPOT light')",
                "emsi_mapping": "e2 white-box search space cap"
            },
            {
                "element": "evaluated_individuals_",
                "category": "Core API & Classes",
                "type_badge": "METHOD",
                "what_it_is_for": "Complete dictionary logging every pipeline string tested across all generations, including CV score and operator count.",
                "how_it_works": "Caches evaluated strings to skip duplicate re-evaluation on identical mutations.",
                "code_usage": "for name, info in tpot.evaluated_individuals_.items(): print(info['internal_cv_score'])",
                "emsi_mapping": "e2 candidate evaluation trace"
            },
            {
                "element": "generations & population_size",
                "category": "Hyperparameters & Knobs",
                "type_badge": "CONFIG",
                "what_it_is_for": "Defines total evolutionary search budget: total evaluations ~= population_size * (generations + 1).",
                "how_it_works": "Higher population explores wider diversity; max_time_mins overrides generation count as a hard deadline.",
                "code_usage": "TPOTClassifier(generations=5, population_size=20, max_time_mins=5)",
                "emsi_mapping": "e2 MODELS_CATALOG params_schema"
            },
            {
                "element": "tpot.export('pipeline.py')",
                "category": "Artifacts & Storage",
                "type_badge": "ARTIFACT",
                "what_it_is_for": "Emits 100% pure Python scikit-learn source code ready for line-by-line security audit, git commit, and zero-TPOT deployment.",
                "how_it_works": "Walks the winning AST tree and serializes clean imports + make_pipeline(...) into target .py path.",
                "code_usage": "tpot.export('exported_intrusion_pipeline.py')",
                "emsi_mapping": "e3/e4 white-box auditable artifact"
            }
        ],
        "parameters_schema": [
            {"param": "generations", "type": "int", "default": "100", "allowed": "1..200 (or None with max_time_mins)", "purpose": "Number of evolutionary cycles of mutation, crossover, and NSGA-II selection."},
            {"param": "population_size", "type": "int", "default": "100", "allowed": "10..200", "purpose": "Number of candidate pipelines retained in every generation."},
            {"param": "scoring", "type": "str", "default": "'accuracy'", "allowed": "'roc_auc', 'accuracy', 'f1', 'balanced_accuracy', 'r2'", "purpose": "Cross-validation objective paired against operator count in Pareto sorting."},
            {"param": "config_dict", "type": "str | dict | None", "default": "None (Full)", "allowed": "None, 'TPOT light', 'TPOT sparse', custom dict", "purpose": "Whitelists approved sklearn transformers/estimators (useful for cyber audits)."},
            {"param": "max_time_mins", "type": "int | None", "default": "None", "allowed": "Minutes (>= 1)", "purpose": "Safety timer halting evolution cleanly and exporting best pipeline so far."},
            {"param": "n_jobs", "type": "int", "default": "1", "allowed": "-1 or CPU core count", "purpose": "Parallelizes Dask/joblib pipeline fitness evaluations across CPU cores."}
        ],
        "project_files_schema": [
            {"file_path": "05_tpot_project/dataset.py", "role": "Data generator", "exports": "generate_network_dataset()", "description": "Creates the synthetic dataset."},
            {"file_path": "05_tpot_project/adapter.py", "role": "Lab adapter", "exports": "Adapter", "description": "Trains the library and collects its real evidence."},
            {"file_path": "05_tpot_project/controls.json", "role": "Settings", "exports": "JSON", "description": "The settings you can change, with their limits."},
            {"file_path": "05_tpot_project/train.py", "role": "Command line", "exports": "Script", "description": "Starts a real run in the lab."},
            {"file_path": "05_tpot_project/predict.py", "role": "Command line", "exports": "Script", "description": "Makes a prediction with a saved model from a run."},
            {"file_path": "05_tpot_project/MANUAL.md", "role": "Guide", "exports": "Markdown", "description": "How the library works, and experiments to try."},
        ]
    },
    "06_autosklearn": {
        "architecture_summary": "Auto-sklearn formulates CASH (Combined Algorithm Selection & Hyperparameter Optimization) using Bayesian SMAC3 Random-Forest surrogates warm-started from 38 statistical OpenML dataset meta-features, followed by Caruana greedy post-hoc ensembling inside a POSIX/Docker sandbox.",
        "architecture_flow": [
            {
                "stage": 1,
                "category": "Internal Engine & Search",
                "role_badge": "1. META-FEATURES",
                "module_name": "MetaLearning Warm-Start (38 Features)",
                "purpose": "Computes dataset skewness, kurtosis, class entropy, and landmarking stats to pull top-25 OpenML prior configs before Trial 1.",
                "input_contract": "X_train, y_train",
                "output_contract": "Seeded SMAC3 Initial Design List"
            },
            {
                "stage": 2,
                "category": "Internal Engine & Search",
                "role_badge": "2. BAYESIAN SMAC3",
                "module_name": "SMAC3 Random Forest Surrogate",
                "purpose": "Models validation loss across 110+ conditional hyperparameters (preprocessor + classifier) via Expected Improvement.",
                "input_contract": "ConfigSpace + Prior Trial Scores",
                "output_contract": "Next High-EI Full Pipeline Config"
            },
            {
                "stage": 3,
                "category": "Core API & Classes",
                "role_badge": "3. PYNISHER SANDBOX",
                "module_name": "pynisher Per-Run Guardrail",
                "purpose": "Isolates every SMAC trial inside forked POSIX worker enforcing strict per_run_time_limit and memory_limit (SIGKILL on OOM).",
                "input_contract": "Trial Subprocess",
                "output_contract": "Validated OOF Predictions or Crashed-Pruned"
            },
            {
                "stage": 4,
                "category": "Internal Engine & Search",
                "role_badge": "4. POST-HOC ENSEMBLE",
                "module_name": "Greedy Ensemble Selection",
                "purpose": "Runs Caruana ensemble selection over the disk-saved library of top historical SMAC trial predictions without re-training.",
                "input_contract": "OOF Trial Matrix (.npy)",
                "output_contract": "Weighted Heterogeneous Ensemble"
            },
            {
                "stage": 5,
                "category": "Artifacts & Storage",
                "role_badge": "5. DOCKERIZED BUNDLE",
                "module_name": "AutoSklearnClassifier.pkl + Container",
                "purpose": "Packages fitted ensemble and scikit-learn pipeline steps inside a reproducible Linux/Docker microservice container.",
                "input_contract": "Final SMAC Ensemble",
                "output_contract": "Dockerized Predictor Service"
            }
        ],
        "elements_catalog": [
            {
                "element": "AutoSklearnClassifier",
                "category": "Core API & Classes",
                "type_badge": "CLASS",
                "what_it_is_for": "Top-level scikit-learn wrapper implementing Meta-Learning + SMAC3 Bayesian CASH + Post-Hoc Ensemble Selection.",
                "how_it_works": "Orchestrates SMAC optimization loop inside temporary run directories, tracking every trial's OOF validation vector.",
                "code_usage": "cls = AutoSklearnClassifier(time_left_for_this_task=120, per_run_time_limit=30); cls.fit(X, y)",
                "emsi_mapping": "e2 POSIX worker (autosklearn_adapter.py)"
            },
            {
                "element": "MetaFeature Extractor (OpenML Priors)",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Eliminates cold-start random search by matching dataset topology against 140 pre-benchmarked OpenML tabular datasets.",
                "how_it_works": "Measures L1 norm distance across 38 meta-features (e.g., landmarking DecisionTree/LDA AUC, missingness, class ratio).",
                "code_usage": "# Controlled by initial_configurations_via_metalearning=25",
                "emsi_mapping": "e2 Stage 1 warm-start trace"
            },
            {
                "element": "SMAC3 (Sequential Model-Based Algorithm Config)",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Solves hierarchical conditional ConfigSpace (choosing both feature preprocessor and estimator hyperparameters jointly).",
                "how_it_works": "Fits a Random Forest surrogate over past configuration vectors to balance exploration and exploitation via Expected Improvement.",
                "code_usage": "# Internal SMAC4HPO / ConfigSpace engine",
                "emsi_mapping": "e2 Stage 3 Bayesian CASH loop"
            },
            {
                "element": "pynisher Resource Enforcer",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Protects worker stability by hard-killing runaway kernel SVM or dense preprocessing trials that exceed RAM or seconds caps.",
                "how_it_works": "Uses POSIX fork + OS resource limits (RLIMIT_AS / SIGALRM), which requires Linux/Docker rather than native Windows.",
                "code_usage": "AutoSklearnClassifier(per_run_time_limit=30, memory_limit=3072)",
                "emsi_mapping": "e2 worker OOM guardrail (Linux/Docker)"
            },
            {
                "element": "EnsembleSelection (Caruana)",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Builds the final weighted ensemble after Bayesian search ends by sampling with replacement from top trial predictions.",
                "how_it_works": "Minimizes combined validation error across saved OOF probability arrays; zero extra fitting required.",
                "code_usage": "cls.show_models()  # Displays ensemble weights and sub-pipelines",
                "emsi_mapping": "e2 Stage 4 ensemble weights"
            },
            {
                "element": "cls.leaderboard() & sprint_statistics()",
                "category": "Core API & Classes",
                "type_badge": "METHOD",
                "what_it_is_for": "Summarizes successful SMAC runs, timeouts, memory crashes, ensemble weights, and individual cost scores.",
                "how_it_works": "Reads SMAC runhistory.json and ensemble trajectory files.",
                "code_usage": "print(cls.sprint_statistics()); df_lb = cls.leaderboard(detailed=True)",
                "emsi_mapping": "e4 Studio SMAC experiment summary"
            },
            {
                "element": "resampling_strategy & metric",
                "category": "Hyperparameters & Knobs",
                "type_badge": "CONFIG",
                "what_it_is_for": "Sets cross-validation strategy (e.g., cv folds vs holdout) and optimization objective inside SMAC.",
                "how_it_works": "Using resampling_strategy='cv' triggers cls.refit(X, y) to retrain winning models across the full dataset before prediction.",
                "code_usage": "AutoSklearnClassifier(resampling_strategy='cv', resampling_strategy_arguments={'folds': 5})",
                "emsi_mapping": "e2 MODELS_CATALOG params_schema"
            },
            {
                "element": "Dockerfile (POSIX Linux Runtime)",
                "category": "Artifacts & Storage",
                "type_badge": "ARTIFACT",
                "what_it_is_for": "Required deployment packaging ensuring swig, gcc, and Linux fork() work reliably even when developers work on Windows.",
                "how_it_works": "Containerizes Python 3.9/3.10 + build-essential + pyrfr for isolated e2 worker execution.",
                "code_usage": "docker build -t emsi-autosklearn-worker 06_autosklearn_project/",
                "emsi_mapping": "e2 container deployment unit"
            }
        ],
        "parameters_schema": [
            {"param": "time_left_for_this_task", "type": "int", "default": "3600", "allowed": "Seconds (>= 60)", "purpose": "Total wall-clock time allocated to meta-learning, SMAC runs, and ensembling."},
            {"param": "per_run_time_limit", "type": "int", "default": "360", "allowed": "Seconds (>= 10)", "purpose": "pynisher hard timeout killing single slow trials (e.g., KernelPCA or SVC)."},
            {"param": "memory_limit", "type": "int", "default": "3072", "allowed": "Megabytes (512..32768)", "purpose": "RAM cap enforced per forked subprocess via POSIX resource limits."},
            {"param": "initial_configurations_via_metalearning", "type": "int", "default": "25", "allowed": "0..25", "purpose": "Number of OpenML prior configs evaluated before pure Bayesian acquisition begins."},
            {"param": "ensemble_size", "type": "int", "default": "50", "allowed": "1..100", "purpose": "Number of greedy ensemble selection iterations (1 disables ensembling)."},
            {"param": "resampling_strategy", "type": "str", "default": "'holdout'", "allowed": "'holdout', 'cv', 'partial-cv'", "purpose": "Controls validation splitting; requires cls.refit() when 'cv' is chosen."}
        ],
        "project_files_schema": [
            {"file_path": "06_autosklearn_project/dataset.py", "role": "Data generator", "exports": "generate_bank_dataset()", "description": "Creates the synthetic dataset."},
            {"file_path": "06_autosklearn_project/adapter.py", "role": "Lab adapter", "exports": "Adapter", "description": "Trains the library and collects its real evidence."},
            {"file_path": "06_autosklearn_project/controls.json", "role": "Settings", "exports": "JSON", "description": "The settings you can change, with their limits."},
            {"file_path": "06_autosklearn_project/train.py", "role": "Command line", "exports": "Script", "description": "Starts a real run in the lab."},
            {"file_path": "06_autosklearn_project/predict.py", "role": "Command line", "exports": "Script", "description": "Makes a prediction with a saved model from a run."},
            {"file_path": "06_autosklearn_project/MANUAL.md", "role": "Guide", "exports": "Markdown", "description": "How the library works, and experiments to try."},
        ]
    },
    "07_tabpfn": {
        "architecture_summary": "TabPFN replaces iterative gradient-descent training with In-Context Learning inside a pre-trained Prior-Data Fitted Transformer: training sets (X_train, y_train) serve as key/value context tokens alongside X_test query tokens in a single 0.00s attention forward pass.",
        "architecture_flow": [
            {
                "stage": 1,
                "category": "Hyperparameters & Knobs",
                "role_badge": "1. SCALE GUARDRAIL",
                "module_name": "Small-Data Validator (<= 10k rows)",
                "purpose": "Verifies dataset fits TabPFN's prior domain constraints (<= 10,000 samples, <= 500 features) cleanly before encoding.",
                "input_contract": "Raw Small Tabular Matrix",
                "output_contract": "Validated Context Window Shape"
            },
            {
                "stage": 2,
                "category": "Internal Engine & Search",
                "role_badge": "2. ENSEMBLE TRANSFORMS",
                "module_name": "Quantile / Feature Rotation Bag",
                "purpose": "Generates N_ensemble_configurations differently scaled & column-permuted context views so attention stays invariant to column order.",
                "input_contract": "(X_train, y_train, X_test)",
                "output_contract": "N Permuted Context-Query Tensors"
            },
            {
                "stage": 3,
                "category": "Core API & Classes",
                "role_badge": "3. ZERO-SHOT FIT",
                "module_name": "TabPFNClassifier.fit()",
                "purpose": "Stores encoded (X_train, y_train) into Transformer context memory in 0.000s with zero weight updates or HPO loops.",
                "input_contract": "Support Set (X_train, y_train)",
                "output_contract": "Stored In-Context Prompt Memory"
            },
            {
                "stage": 4,
                "category": "Internal Engine & Search",
                "role_badge": "4. BAYESIAN ATTENTION",
                "module_name": "Bi-Axial Transformer Forward Pass",
                "purpose": "Approximates exact Bayesian posterior predictive distribution P(y | x_test, X_train, y_train) in one 2-way attention pass.",
                "input_contract": "Context Tokens + Query X_test",
                "output_contract": "Posterior Class Logits per Transform"
            },
            {
                "stage": 5,
                "category": "Artifacts & Storage",
                "role_badge": "5. CONTEXT BUNDLE",
                "module_name": "Pretrained Weights + X_train Cache",
                "purpose": "Deploys static frozen PFN foundation checkpoint alongside serialized training support set (or small context prompt) for inference.",
                "input_contract": "Frozen PFN Checkpoint + Support Set",
                "output_contract": "5-30ms Zero-Shot Predictor"
            }
        ],
        "elements_catalog": [
            {
                "element": "TabPFNClassifier / TabPFNRegressor",
                "category": "Core API & Classes",
                "type_badge": "CLASS",
                "what_it_is_for": "Drop-in scikit-learn interface around the pre-trained Prior-Data Fitted Network (PFN) tabular foundation model.",
                "how_it_works": "Replaces iterative solver loops with context storage in fit() and Transformer forward-pass posterior estimation in predict_proba().",
                "code_usage": "clf = TabPFNClassifier(device='cpu', n_estimators=8); clf.fit(X_train, y_train)",
                "emsi_mapping": "e2-training-service (tabpfn_adapter.py)"
            },
            {
                "element": "Prior-Data Fitted Network (PFN) Weights",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Foundation model pre-trained offline on millions of synthetic Structural Causal Models (SCMs) & Bayesian Neural Nets.",
                "how_it_works": "Learns general tabular inductive biases beforehand so new domain datasets need zero task-specific gradient training.",
                "code_usage": "# Automatically downloaded/cached checkpoint weights (.ckpt)",
                "emsi_mapping": "e2 read-only model weight cache"
            },
            {
                "element": "In-Context Learning (ICL) Attention",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Enables every test sample to attend directly across all training rows & feature columns simultaneously.",
                "how_it_works": "Computes alternating feature-wise attention and sample-wise attention with causal masking preventing test-to-test leakage.",
                "code_usage": "probs = clf.predict_proba(X_test)  # Single forward attention pass",
                "emsi_mapping": "e2 fast small-data prototyping path"
            },
            {
                "element": "Preprocessing Ensembling (Permutations)",
                "category": "Internal Engine & Search",
                "type_badge": "ENGINE",
                "what_it_is_for": "Stabilizes predictions by averaging multiple power/quantile scalings, SVD embeddings, and column orderings.",
                "how_it_works": "Runs n_estimators (default 4-8) slightly varied context views and averages resulting softmax distributions.",
                "code_usage": "TabPFNClassifier(n_estimators=8)  # Higher boosts calibration",
                "emsi_mapping": "e2 variance-reduction setting"
            },
            {
                "element": "fit() vs predict_proba() Contract",
                "category": "Core API & Classes",
                "type_badge": "METHOD",
                "what_it_is_for": "Shifts all compute cost from fit() (0.00s memory store) into predict_proba() (quadratic attention over support rows).",
                "how_it_works": "Must persist X_train/y_train alongside the checkpoint since the support set IS the context prompt at inference time.",
                "code_usage": "clf.fit(X_train, y_train); pred = clf.predict_proba(X_new)",
                "emsi_mapping": "e2 inference memory note (support set caching)"
            },
            {
                "element": "device & ignore_pretraining_limits",
                "category": "Hyperparameters & Knobs",
                "type_badge": "CONFIG",
                "what_it_is_for": "Selects GPU CUDA acceleration vs CPU inference and explicitly controls behavior beyond pre-trained size limits.",
                "how_it_works": "On GPU forward passes complete in ~5ms; CPU handles 500-2000 rows comfortably in <50ms.",
                "code_usage": "TabPFNClassifier(device='auto', ignore_pretraining_limits=False)",
                "emsi_mapping": "e2 hardware router (CPU vs CUDA)"
            },
            {
                "element": "n_estimators (Context Configs)",
                "category": "Hyperparameters & Knobs",
                "type_badge": "CONFIG",
                "what_it_is_for": "Balances ensemble calibration against forward-pass latency (more context views = better AUC, linear latency increase).",
                "how_it_works": "Runs batched forward passes across context variations.",
                "code_usage": "TabPFNClassifier(n_estimators=4)",
                "emsi_mapping": "e2 MODELS_CATALOG params_schema"
            },
            {
                "element": "Support Set & Checkpoint (.ckpt/.pkl)",
                "category": "Artifacts & Storage",
                "type_badge": "ARTIFACT",
                "what_it_is_for": "Stores both frozen foundation weights and the training context matrix required to score future patient records.",
                "how_it_works": "Unlike tree pickles which discard X_train, TabPFN predictors serialize compressed training context embeddings.",
                "code_usage": "joblib.dump(clf, 'tabpfn_biomarker_context.pkl')",
                "emsi_mapping": "e2 /models/registry (small-data model store)"
            }
        ],
        "parameters_schema": [
            {"param": "device", "type": "str", "default": "'auto'", "allowed": "'auto', 'cpu', 'cuda', 'mps'", "purpose": "Selects inference hardware accelerator for Transformer attention forward passes."},
            {"param": "n_estimators", "type": "int", "default": "4 (or 8)", "allowed": "1..32", "purpose": "Number of feature/quantile permutation views averaged at inference time."},
            {"param": "softmax_temperature", "type": "float", "default": "0.9", "allowed": "0.5..1.5", "purpose": "Calibrates output probability sharpness from posterior logits."},
            {"param": "balance_probabilities", "type": "bool", "default": "False", "allowed": "True / False", "purpose": "Adjusts posterior predictions against class prior frequency on imbalanced datasets."},
            {"param": "fit_mode", "type": "str", "default": "'fit_preprocessors'", "allowed": "'low_memory', 'fit_preprocessors', 'fit_with_cache'", "purpose": "Controls KV-cache reuse across repeated predict_proba calls on fixed support data."},
            {"param": "ignore_pretraining_limits", "type": "bool", "default": "False", "allowed": "True / False", "purpose": "Allows scaling beyond ~10,000 rows or ~500 columns (risks degradation if enabled blindly)."}
        ],
        "project_files_schema": [
            {"file_path": "07_tabpfn_project/dataset.py", "role": "Data generator", "exports": "generate_clinical_biomarker_dataset()", "description": "Creates the synthetic dataset."},
            {"file_path": "07_tabpfn_project/adapter.py", "role": "Lab adapter", "exports": "Adapter", "description": "Trains the library and collects its real evidence."},
            {"file_path": "07_tabpfn_project/controls.json", "role": "Settings", "exports": "JSON", "description": "The settings you can change, with their limits."},
            {"file_path": "07_tabpfn_project/train.py", "role": "Command line", "exports": "Script", "description": "Starts a real run in the lab."},
            {"file_path": "07_tabpfn_project/predict.py", "role": "Command line", "exports": "Script", "description": "Makes a prediction with a saved model from a run."},
            {"file_path": "07_tabpfn_project/MANUAL.md", "role": "Guide", "exports": "Markdown", "description": "How the library works, and experiments to try."},
        ]
    },
    "08_agentic_automl": {
        "architecture_summary": "A local LLM proposes JSON plans. Fixed code checks them, trains the models and chooses the final one. Prompts, replies, repairs and trial results are saved as evidence.",
        "architecture_flow": [
            {
                "stage": 1,
                "category": "Core API & Classes",
                "role_badge": "1. SUMMARY",
                "module_name": "profile()",
                "purpose": "Summarizes the training columns without sharing any rows.",
                "input_contract": "Training data",
                "output_contract": "Summary statistics"
            },
            {
                "stage": 2,
                "category": "Internal Engine & Search",
                "role_badge": "2. PLAN",
                "module_name": "OllamaPlanner.plan()",
                "purpose": "Asks the local LLM for models and settings.",
                "input_contract": "Summary and allowed limits",
                "output_contract": "JSON plan"
            },
            {
                "stage": 3,
                "category": "Internal Engine & Search",
                "role_badge": "3. CHECK",
                "module_name": "Plan.check_allowed()",
                "purpose": "Rejects any model or setting that isn't allowed.",
                "input_contract": "JSON plan",
                "output_contract": "Checked plan or an error to fix"
            },
            {
                "stage": 4,
                "category": "Internal Engine & Search",
                "role_badge": "4. TRAIN",
                "module_name": "Adapter._try()",
                "purpose": "Cross-validates each candidate with fixed scikit-learn code.",
                "input_contract": "Checked candidate",
                "output_contract": "Validation score or the real error"
            },
            {
                "stage": 5,
                "category": "Artifacts & Storage",
                "role_badge": "5. CHOOSE",
                "module_name": "Adapter.collect_trace()",
                "purpose": "Saves the choice and the rule used to make it.",
                "input_contract": "Trial scores",
                "output_contract": "Chosen trial and evidence"
            }
        ],
        "elements_catalog": [
            {
                "element": "OllamaPlanner",
                "category": "Core API & Classes",
                "type_badge": "CLASS",
                "what_it_is_for": "Talks to the local LLM.",
                "how_it_works": "Calls Ollama, which can use the GPU, and saves each reply it receives.",
                "code_usage": "plan, repairs, seconds = planner.plan(...)",
                "emsi_mapping": "Proposal only: E3 planning"
            },
            {
                "element": "Plan",
                "category": "Core API & Classes",
                "type_badge": "CLASS",
                "what_it_is_for": "Defines what a valid plan looks like.",
                "how_it_works": "Uses Pydantic and rejects unknown fields.",
                "code_usage": "Plan.model_validate_json(text, context=...)",
                "emsi_mapping": "Proposal only: E3 plan format"
            },
            {
                "element": "ALLOWED",
                "category": "Hyperparameters & Knobs",
                "type_badge": "CONFIG",
                "what_it_is_for": "Lists the models and settings the LLM can use.",
                "how_it_works": "Each setting has a type, a minimum and a maximum.",
                "code_usage": "ALLOWED['regression']['ridge']",
                "emsi_mapping": "Proposal only: E2 model catalogue"
            },
            {
                "element": "Adapter.fit()",
                "category": "Internal Engine & Search",
                "type_badge": "METHOD",
                "what_it_is_for": "Runs the planning and training rounds.",
                "how_it_works": "Trains only with scikit-learn code from this project.",
                "code_usage": "python train.py --set rounds=2",
                "emsi_mapping": "Proposal only: E2 training"
            },
            {
                "element": "llm_calls.jsonl",
                "category": "Artifacts & Storage",
                "type_badge": "ARTIFACT",
                "what_it_is_for": "Stores evidence from each LLM reply.",
                "how_it_works": "Has one line for each reply, including any problem found.",
                "code_usage": "Open it in step 4 of the Lab",
                "emsi_mapping": "Proposal only: E3 audit log"
            }
        ],
        "parameters_schema": [
            {
                "param": "rounds",
                "type": "int",
                "default": "2",
                "allowed": "1 to 5",
                "purpose": "How many times the LLM can plan."
            },
            {
                "param": "candidates_per_round",
                "type": "int",
                "default": "2",
                "allowed": "1 to 4",
                "purpose": "The most models the LLM can propose in each round."
            },
            {
                "param": "models",
                "type": "list",
                "default": "The three tree-based models",
                "allowed": "Depends on the task",
                "purpose": "The models the LLM can use."
            },
            {
                "param": "n_splits",
                "type": "int",
                "default": "5",
                "allowed": "2 to 10",
                "purpose": "The number of cross-validation folds."
            },
            {
                "param": "time_limit_s",
                "type": "int",
                "default": "600",
                "allowed": "30 to 3000",
                "purpose": "No new round or model starts after this time."
            }
        ],
        "project_files_schema": [
            {
                "file_path": "08_agentic_automl_project/dataset.py",
                "role": "Data generator",
                "exports": "generate_customer_value_dataset()",
                "description": "Creates the synthetic dataset."
            },
            {
                "file_path": "08_agentic_automl_project/adapter.py",
                "role": "Lab adapter",
                "exports": "Adapter",
                "description": "Trains the library and collects its real evidence."
            },
            {
                "file_path": "08_agentic_automl_project/agent_system.py",
                "role": "Planner",
                "exports": "OllamaPlanner",
                "description": "Asks the LLM for a JSON plan and checks it."
            },
            {
                "file_path": "08_agentic_automl_project/controls.json",
                "role": "Settings",
                "exports": "JSON",
                "description": "The settings you can change, with their limits."
            },
            {
                "file_path": "08_agentic_automl_project/train.py",
                "role": "Command line",
                "exports": "Script",
                "description": "Starts a real run in the lab."
            },
            {
                "file_path": "08_agentic_automl_project/predict.py",
                "role": "Command line",
                "exports": "Script",
                "description": "Makes a prediction with a saved model from a run."
            },
            {
                "file_path": "08_agentic_automl_project/MANUAL.md",
                "role": "Guide",
                "exports": "Markdown",
                "description": "How the library works, and experiments to try."
            }
        ]
    }
}


def get_dataset(project_id: str, n_samples: int = 500) -> dict:
    """Generates and returns dataset summary and rows for the project."""
    if project_id not in PROJECTS_META:
        raise ValueError(f"Unknown project {project_id}")

    meta = PROJECTS_META[project_id]

    if project_id == "01_autogluon":
        mod = load_project_script("01_autogluon_project", "dataset")
        df = mod.generate_churn_dataset(n_samples=n_samples)
    elif project_id == "02_flaml":
        mod = load_project_script("02_flaml_project", "dataset")
        df = mod.generate_loan_dataset(n_samples=n_samples)
    elif project_id == "03_h2o_automl":
        mod = load_project_script("03_h2o_automl_project", "dataset")
        df = mod.generate_attrition_dataset(n_samples=n_samples)
    elif project_id == "04_pycaret":
        mod = load_project_script("04_pycaret_project", "dataset")
        df = mod.generate_cardio_dataset(n_samples=n_samples)
    elif project_id == "05_tpot":
        mod = load_project_script("05_tpot_project", "dataset")
        df = mod.generate_network_dataset(n_samples=n_samples)
    elif project_id == "06_autosklearn":
        mod = load_project_script("06_autosklearn_project", "dataset")
        df = mod.generate_bank_dataset(n_samples=n_samples)
    elif project_id == "07_tabpfn":
        mod = load_project_script("07_tabpfn_project", "dataset")
        df = mod.generate_clinical_biomarker_dataset(n_samples=n_samples)
    elif project_id == "08_agentic_automl":
        mod = load_project_script("08_agentic_automl_project", "dataset")
        df = mod.generate_customer_value_dataset(n_samples=n_samples)

    # Compute quick stats
    stats = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            stats[col] = {
                "type": "numeric",
                "min": float(np.nanmin(df[col])),
                "max": float(np.nanmax(df[col])),
                "mean": float(np.nanmean(df[col])),
                "missing": int(df[col].isna().sum())
            }
        else:
            top_vals = df[col].value_counts().head(3).to_dict()
            stats[col] = {
                "type": "categorical",
                "unique": int(df[col].nunique()),
                "top": {str(k): int(v) for k, v in top_vals.items()},
                "missing": int(df[col].isna().sum())
            }

    preview_records = df.head(30).replace({np.nan: None}).to_dict(orient="records")

    return {
        "project_id": project_id,
        "dataset_name": meta["dataset_name"],
        "target": meta["target"],
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "columns": list(df.columns),
        "stats": stats,
        "preview": preview_records
    }


def get_manual_content(project_id: str) -> str:
    """Reads the project's MANUAL.md content."""
    if project_id not in PROJECTS_META:
        return "# Project Manual Not Found"
    folder = PROJECTS_META[project_id]["folder"]
    manual_path = os.path.join(BASE_DIR, folder, "MANUAL.md")
    if os.path.exists(manual_path):
        with open(manual_path, "r", encoding="utf-8") as f:
            return f.read()
    return f"# Manual for {PROJECTS_META[project_id]['name']}\n\nManual file not found."


def get_selection_process(project_id: str) -> dict:
    """Reference theory and integration proposals for a library. Contains no run results."""
    if project_id not in SELECTION_PROCESS_META:
        raise ValueError(f"Unknown project {project_id}")
    payload = dict(SELECTION_PROCESS_META[project_id])
    payload.update(INTEGRATION_PROPOSALS.get(project_id, {}))
    if project_id in LIBRARY_SCHEMA_DATA:
        payload["library_schema"] = LIBRARY_SCHEMA_DATA[project_id]
    payload["kind"] = "reference"
    return payload


# Rule-based guide: fixed rules written by the team. It never looks at run results.
RUNTIME_SUPPORT = {
    "java": {"03_h2o_automl"},
    "cpp_go": {"01_autogluon", "03_h2o_automl"},
}
READABLE_PIPELINE = {"04_pycaret", "05_tpot", "08_agentic_automl"}
PRIORITY_POINTS = {
    "accuracy": {
        "01_autogluon": (3, "Combines several models (bagging, optional stacking)."),
        "06_autosklearn": (2, "Bayesian search followed by an ensemble."),
    },
    "latency": {"03_h2o_automl": (3, "Can export a MOJO that runs without Python.")},
    "budget": {"02_flaml": (3, "Starts with cheap settings and works within a time limit.")},
    "audit": {
        "05_tpot": (3, "The final result is a readable pipeline."),
        "04_pycaret": (2, "Each step is a separate, visible call."),
    },
    "zeroshot": {"07_tabpfn": (3, "Pretrained model: no model search on your data.")},
    "mlops": {"04_pycaret": (3, "Simple API with optional MLflow tracking.")},
    "planning": {"08_agentic_automl": (3, "An LLM proposes a plan from the column descriptions.")},
}


def arbitrate_automl_choice(constraints: dict) -> dict:
    """Apply the hard filters (runtime, audit), then add rule points. May return no match."""
    priority = str(constraints.get("priority", "accuracy")).lower()
    env = str(constraints.get("env", "python")).lower()
    max_latency = float(constraints.get("max_latency_ms", 50.0))
    if priority not in PRIORITY_POINTS:
        raise ValueError(f"Unknown priority '{priority}'")
    if env != "python" and env not in RUNTIME_SUPPORT:
        raise ValueError(f"Unknown runtime '{env}'")

    rankings, excluded = [], []
    for pid, meta in PROJECTS_META.items():
        entry = {"id": pid, "name": meta["name"], "reference_latency": meta["latency"]}

        blockers = []
        if env in RUNTIME_SUPPORT and pid not in RUNTIME_SUPPORT[env]:
            blockers.append(f"No supported export for the '{env}' runtime in our rules.")
        if constraints.get("requires_audit") and pid not in READABLE_PIPELINE:
            blockers.append("The final model is not a readable pipeline in our rules.")
        if blockers:
            excluded.append({**entry, "reasons": blockers})
            continue

        points, reasons = 0, []
        if pid in PRIORITY_POINTS[priority]:
            gained, why = PRIORITY_POINTS[priority][pid]
            points += gained
            reasons.append(f"+{gained}: {why}")
        if max_latency < 2.0 and pid == "03_h2o_automl":
            points += 2
            reasons.append("+2: MOJO is designed for fast scoring (measure it on your own model).")
        if constraints.get("budget_tight") and pid in ("02_flaml", "07_tabpfn"):
            gained = 2 if pid == "02_flaml" else 1
            points += gained
            reasons.append(f"+{gained}: Suits a small training budget.")
        rankings.append({**entry, "points": points, "reasons": reasons or ["No rule matched."]})

    rankings.sort(key=lambda r: -r["points"])
    top = rankings[0]["points"] if rankings else 0
    best = [r for r in rankings if r["points"] == top] if top > 0 else []
    if not rankings:
        message = "No library meets all the required conditions."
    elif not best:
        message = "No rule separates the remaining libraries. Compare real runs instead."
    elif len(best) > 1:
        message = "Tie: " + ", ".join(r["name"] for r in best)
    else:
        message = best[0]["name"]

    return {
        "kind": "rule_based_guide",
        "recommended_ids": [r["id"] for r in best],
        "message": message,
        "rankings": rankings,
        "excluded": excluded,
    }
