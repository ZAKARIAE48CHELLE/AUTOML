"""Run facts computed for the model (browser test of 2026-12-26: real E2 runs of project p_f4223e96)."""
from app.tools.read_tools import pick_best, run_notes, run_summary, run_view

CV_PERFECT = {"accuracy": 1.0, "balanced_accuracy": 1.0, "f1": 1.0, "f1_macro": 1.0, "roc_auc": 1.0, "brier_score": 0.0085}
LR_4027 = {"id": "run_dfeaf627", "model_id": "logistic_regression", "primary_metric": "f1", "test_evaluated": False,
           "metrics": {"accuracy": 0.9, "balanced_accuracy": 0.5, "f1": 0.8526, "f1_macro": 0.4737, "roc_auc": 1.0}}
RF_9600 = {"id": "run_f1908325", "model_id": "random_forest", "primary_metric": "f1_macro", "metrics": CV_PERFECT,
           "test_metrics": {"balanced_accuracy": 0.5, "f1": 0.7576, "f1_macro": 0.4545}, "test_evaluated": True}
LR_D3EA = {"id": "run_ca04a450", "model_id": "logistic_regression", "primary_metric": "f1_macro", "metrics": CV_PERFECT,
           "test_metrics": {"balanced_accuracy": 0.75, "f1": 0.9048, "f1_macro": 0.8095}, "test_evaluated": True}
RF_CV_ONLY = {"id": "run_56d430af", "model_id": "random_forest", "primary_metric": "f1_macro", "metrics": CV_PERFECT}


def test_imperfect_run_is_never_called_perfect():
    notes = " ".join(run_notes(LR_4027))
    assert "inférieurs à 1.0 (donc pas parfaits)" in notes and "f1 0.8526" in notes and "balanced_accuracy 0.5" in notes
    assert "exactement 1.0 en validation croisée pour : roc_auc" in notes          # only roc_auc is 1.0
    assert "classe majoritaire" in notes and "en validation croisée" in notes


def test_test_scores_are_given_apart_from_validation_scores():
    v = run_view(LR_D3EA)
    assert v["validation_metrics"]["balanced_accuracy (Exactitude équilibrée)"] == 1.0 and len(v["validation_metrics"]) == len(CV_PERFECT)
    assert v["test_metrics"]["f1_macro (F1 (Macro))"] == 0.8095
    assert v["score"] == 0.8095 and v["score_on"] == "test" and v["test_evaluated"]
    notes = " ".join(v["notes"])
    assert "chute de 1.0 (validation croisée) à 0.8095 (test)" in notes
    assert "classe majoritaire" not in notes                                    # 1.0 / 0.75 is not majority-class


def test_untested_run_says_cross_validation_did_happen():
    assert "ne veut pas dire qu'il n'y a pas eu de validation croisée" in " ".join(run_notes(LR_4027))


def test_best_run_prefers_test_scores_then_the_metric():
    assert pick_best([RF_CV_ONLY, RF_9600, LR_D3EA])["id"] == "run_ca04a450"    # 0.8095 > 0.4545, CV-only 1.0 ranks after
    assert pick_best([RF_CV_ONLY, LR_4027])["id"] == "run_56d430af"


def test_summary_is_one_readable_line_not_a_dict():
    s = run_summary(RF_9600)
    assert s == "random_forest (run_f1908325) : f1_macro 0.4545 sur le jeu de test" and "{" not in s


def test_list_experiments_puts_the_best_run_within_the_agent_cut(monkeypatch):
    """Browser test: 33 runs in p_f4223e96, best_run_id came after the 6000-character cut and the model never saw it."""
    import json
    import fakes
    from app.tools import ToolContext, build_registry
    from app.tools.dispatcher import dispatch
    many = [{**RF_CV_ONLY, "id": f"run_cv{i:02d}", "project_id": fakes.PROJECT} for i in range(40)]
    monkeypatch.setattr(fakes, "RUNS", many + [{**RF_9600, "project_id": fakes.PROJECT}, {**LR_D3EA, "project_id": fakes.PROJECT}])
    clients, *_ = fakes.make_clients()
    data = dispatch(build_registry(), "list_experiments", {}, ToolContext(project_id=fakes.PROJECT, mode="guided", clients=clients))["data"]
    seen = json.dumps(data, ensure_ascii=False, default=str)[:6000]
    assert data["best_run_id"] == "run_ca04a450" and '"best_run_id": "run_ca04a450"' in seen and "0.8095" in seen
    assert data["n_runs"] == 42 and len(data["runs"]) == 42 and data["n_test_evaluated"] == 2


def test_diagnosis_is_computed_from_the_scores_and_params():
    """Browser test 2026-12-26: test above validation called overfitting, balanced accuracy 0.5 called overfitting,
    C=0.0001 answered with 'more regularisation', a tuned model sent back to tuning."""
    better_on_test = {"id": "run_t", "model_id": "random_forest", "primary_metric": "f1", "metrics": {"f1": 0.77},
                      "test_metrics": {"f1": 0.98}}
    notes = " ".join(run_notes(better_on_test))
    assert "meilleur sur le test (0.98) qu'en validation croisée (0.77) : ce n'est pas du surapprentissage" in notes
    assert "chute" not in notes
    assert "Ce n'est pas du surapprentissage" in " ".join(run_notes(LR_4027))           # balanced accuracy 0.5
    weak = {**LR_4027, "params": {"C": 0.0001}}
    assert "augmenter C (moins de régularisation)" in " ".join(run_notes(weak))
    tuned = {**RF_9600, "name": "DAG n9 Best"}
    assert "déjà le résultat d'un tuning" in " ".join(run_notes(tuned))
