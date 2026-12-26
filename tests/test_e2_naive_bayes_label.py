"""The catalog names the naive Bayes that text workflows really train (BernoulliNB also accepts negative columns, MultinomialNB doesn't)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "services" / "e2-training-service" / "app"))

from engine import trainer  # noqa: E402


def test_the_label_matches_the_trained_model():
    label = next(m["label"] for m in json.loads((ROOT / "packages/contracts/models.json").read_text(encoding="utf-8"))["models"] if m["id"] == "naive_bayes")
    trained = type(trainer.get_estimator("naive_bayes", "text_classification")).__name__
    assert trained == "BernoulliNB" and "Bernoulli" in label
