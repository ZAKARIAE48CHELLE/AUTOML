"""Isolation Forest with its default « Échantillon par arbre » (100 %): JSON turns 1.0 into 1, which scikit-learn reads as one row per tree."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "services" / "e2-training-service" / "app"))

from engine import trainer  # noqa: E402


def test_the_default_sample_is_all_rows_not_one_row():
    X = np.vstack([np.random.default_rng(0).normal(size=(95, 2)), np.full((5, 2), 9.0)])
    scores = trainer.get_estimator("isolation_forest", "anomaly_detection", {"n_estimators": 50, "max_samples": 1}).fit(X).decision_function(X)
    assert scores.std() > 0 and scores[95:].max() < scores[:95].min()


def test_other_samples_are_left_as_given():
    for value in (0.5, 64):   # a share, or a real number of rows
        assert trainer.get_estimator("isolation_forest", "anomaly_detection", {"max_samples": value}).max_samples == value
