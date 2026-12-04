"""AutoGluon adapter. Evidence comes from AutoGluon's leaderboard and model info."""
import json

from autogluon.tabular import TabularPredictor

from lab.contracts import LabError, write_json

TARGET = "__lab_target__"
METRIC = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "root_mean_squared_error"}


def find_weights(value):
    """Find the ensemble weights in AutoGluon's nested model info."""
    if isinstance(value, dict):
        if isinstance(value.get("model_weights"), dict):
            return value["model_weights"]
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for item in value:
            found = find_weights(item)
            if found:
                return found
    return None


class Adapter:
    def __init__(self, meta, controls, run_dir, log):
        self.meta, self.controls, self.run_dir, self.log = meta, controls, run_dir, log
        self.path = run_dir / "model" / "autogluon"
        self.model = None

    def fit(self, X, y):
        c = self.controls
        if c["stack_levels"] and not c["bag_folds"]:
            raise LabError("Stacking needs bagging. Set the bagging folds to at least 2, or the stack levels to 0.")
        settings = {
            "presets": c["preset"],
            "time_limit": c["time_limit_s"],
            "hyperparameters": {name: {} for name in c["models"]},
            "num_bag_folds": c["bag_folds"],
            "num_stack_levels": c["stack_levels"],
            "dynamic_stacking": False,
            "auto_stack": False,
            "num_cpus": c["threads"],
            "num_gpus": 0,
            "verbosity": 2,
        }
        if c["bag_folds"]:
            settings["num_bag_sets"] = 1
            settings["ag_args_ensemble"] = {"fold_fitting_strategy": "sequential_local"}
        write_json(self.run_dir / "autogluon_settings.json", settings)
        self.log.add("measured", "train", "These exact settings were passed to AutoGluon", settings,
                     evidence="autogluon_settings.json")
        self.path.parent.mkdir(exist_ok=True)
        self.model = TabularPredictor(label=TARGET, problem_type=self.meta["task"],
                                      eval_metric=METRIC[self.meta["task"]], path=str(self.path))
        self.model.fit(X.assign(**{TARGET: y}), **settings)
        if not self.model.model_names():
            raise LabError("AutoGluon didn't finish any models. Try a longer time limit.")

    def collect_trace(self):
        board = self.model.leaderboard(silent=True)
        board.to_csv(str(self.run_dir / "leaderboard.csv"), index=False)
        rows = json.loads(board.to_json(orient="records"))
        best = self.model.model_best
        # JSON can't store NaN or infinity, so save those numbers as null.
        info = json.loads(json.dumps(self.model.info(), default=str), parse_constant=lambda _: None)
        write_json(self.run_dir / "autogluon_info.json", info)
        weights = find_weights(info.get("model_info", {}).get(best, {}))
        for row in rows:
            self.log.add("library", "search", "Trained %s (stack level %s)" % (row["model"], row.get("stack_level")),
                         row, evidence="leaderboard.csv")
        self.log.add("library", "choose", "AutoGluon chose %s" % best, {"ensemble_weights": weights},
                     evidence="autogluon_info.json")
        missing = ["AutoGluon doesn't provide a written reason for each choice. Its console output is in output.log."]
        if weights is None:
            missing.append("No ensemble weights were found for the chosen model.")
        return {
            "metric": METRIC[self.meta["task"]],
            "loss_meaning": "Higher score_val is better (AutoGluon changes the sign of error metrics).",
            "validation": ("%d-fold bagging" % self.controls["bag_folds"] if self.controls["bag_folds"]
                           else "a validation set chosen by AutoGluon"),
            "trials": rows,
            "chosen_trial": best,
            "ensemble_weights": [{"model": k, "weight": float(v)} for k, v in (weights or {}).items()],
            "final_model": {"name": best, "description": json.dumps(weights or {}, indent=2)},
            "not_available": missing,
        }

    def predict(self, X):
        if self.meta["task"] == "regression":
            return self.model.predict(X).to_numpy()
        return self.model.predict_proba(X)[list(range(len(self.meta["classes"])))].to_numpy()

    def save(self, model_dir):
        pass  # AutoGluon saves its models in model/autogluon during training

    def load(self, model_dir):
        self.model = TabularPredictor.load(str(model_dir / "autogluon"))
