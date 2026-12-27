"""Metric names in an answer must match their values: "0.75 pour la précision" when 0.75 is the balanced accuracy is
caught here, from the scores the tools returned (labels from the shared catalog)."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Set

from .contracts import contracts


def label(metric: str) -> str:
    return (contracts.METRICS.get(metric) or {}).get("label", metric)


def labeled(metrics: Dict[str, Any] | None) -> Dict[str, Any] | None:
    """{"balanced_accuracy": 0.75} -> {"balanced_accuracy (Exactitude équilibrée)": 0.75}: the model reads the French
    name with each score instead of translating the id itself."""
    return None if metrics is None else {f"{k} ({label(k)})" if label(k) != k else k: v for k, v in metrics.items()}


# every way a metric is named: its id, the id with spaces, its catalog label; longest first so "exactitude équilibrée"
# wins over "exactitude" and "f1_macro" over "f1"
_NAMES = sorted({(n.lower(), m) for m in contracts.METRICS for n in (m, m.replace("_", " "), label(m))},
                key=lambda x: -len(x[0]))
_NAME_RX = re.compile("|".join(rf"(?<![\w]){re.escape(n)}(?![\w])" for n, _ in _NAMES), re.IGNORECASE)
_NUM_RX = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?(?![\w])")
_NAME_TO_METRIC = {n: m for n, m in _NAMES}
_NUM_THEN_NAME = re.compile(r"^[\s*`]*(?:pour|en|sur|de|d'|d’)?\s*(?:la|le|les|l'|l’)?\s*[\s*`«\"']*$", re.IGNORECASE)
_NAME_THEN_NUM = re.compile(r"^[\s*`»\"')]*(?:\([^()\d]*\))?[\s*`]*(?:est|vaut|atteint|égale|passe|chute|tombe)?\s*"
                            r"(?:de|d'|d’|à|:|=)?\s*(?:seulement|environ)?[\s*`]*$", re.IGNORECASE)


def metric_values(payloads: Iterable[Any]) -> Dict[str, Set[float]]:
    """Every value each metric takes in the tool results (any run, validation or test, raw or labeled key)."""
    out: Dict[str, Set[float]] = {}

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                m = str(k).split(" (")[0]
                if m in contracts.METRICS and isinstance(v, (int, float)) and not isinstance(v, bool):
                    out.setdefault(m, set()).add(float(v))
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for p in payloads:
        walk(p)
    return out


_SENTENCE_RX = re.compile(r"\n|(?<!\d)[.!?;]|[.!?;](?!\d)")
_TEST_RX = re.compile(r"\btest", re.IGNORECASE)
# a sentence about validation, or one saying there is no test score, makes no test claim
_VALIDATION_RX = re.compile(r"validation|crois|\bcv\b|\bpas\b|\baucun|\bsans\b|non exécuté|\bno\b|\bnot\b|without", re.IGNORECASE)


def split_values(payloads: Iterable[Any]) -> Dict[str, Set[float]]:
    """Scores by split: {"test": ..., "validation": ...} from the test_metrics / validation_metrics (or metrics) blocks."""
    out: Dict[str, Set[float]] = {"test": set(), "validation": set()}

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                split = "test" if k == "test_metrics" else "validation" if k in ("validation_metrics", "metrics") else None
                if split and isinstance(v, dict):
                    out[split] |= {float(n) for n in v.values() if isinstance(n, (int, float)) and not isinstance(n, bool)}
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for p in payloads:
        walk(p)
    return out


def wrong_split(answer: str, payloads: Iterable[Any]) -> List[str]:
    """A number in a sentence about the test (and not about validation) that is only ever a validation score."""
    vals = split_values(payloads)
    near = lambda v, ks: any(abs(v - k) < 5e-4 for k in ks)   # noqa: E731
    problems = []
    for sentence in _SENTENCE_RX.split(answer):
        if not _TEST_RX.search(sentence) or _VALIDATION_RX.search(sentence):
            continue
        for num in _NUM_RX.finditer(sentence):
            v = float(num.group(0).replace(",", "."))
            if near(v, vals["validation"]) and not near(v, vals["test"]):
                problems.append(f"{num.group(0)} n'est pas un score de test : c'est un score de validation croisée")
    return problems


_RUN_RX = re.compile(r"\brun_[0-9a-f]{6,}\b")


def run_values(payloads: Iterable[Any]) -> Dict[str, Set[float]]:
    """Every value of each run in the tool results: {run_id: its validation and test scores and hyperparameters}."""
    out: Dict[str, Set[float]] = {}

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            rid = x.get("run_id") or (x.get("id") if str(x.get("id", "")).startswith("run_") else None)
            if rid:
                for k in ("validation_metrics", "test_metrics", "metrics", "params"):
                    out.setdefault(rid, set()).update(float(v) for v in (x.get(k) or {}).values()
                                                      if isinstance(v, (int, float)) and not isinstance(v, bool))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for p in payloads:
        walk(p)
    return out


def wrong_run(answer: str, payloads: Iterable[Any]) -> List[str]:
    """A decimal value (score or hyperparameter) written after a run id (the last one named before it) that is a score of another run only."""
    runs = run_values(payloads)
    near = lambda v, ks: any(abs(v - k) < 5e-4 for k in ks)   # noqa: E731
    mentions = [(m.start(), m.group(0)) for m in _RUN_RX.finditer(answer)]
    problems = []
    for num in _NUM_RX.finditer(answer):
        if not re.search(r"[.,]", num.group(0)):
            continue   # counts, budgets, minutes: not scores
        rid = next((r for pos, r in reversed(mentions) if pos < num.start()), None)
        v = float(num.group(0).replace(",", "."))
        if not rid or near(v, runs.get(rid, ())):
            continue
        owners = [r for r, ks in runs.items() if r != rid and near(v, ks)]
        if owners:
            problems.append(f"{num.group(0)} n'est pas un score de {rid} (c'est celui de {' ou '.join(owners)})"
                            + ("" if rid in runs else " : lis ses scores avec get_experiment"))
    return problems


def mislabeled(answer: str, payloads: Iterable[Any]) -> List[str]:
    """Each "number named as metric X" where X never takes that value in the tool results, as a short French note
    naming the metric(s) that do have it."""
    values = metric_values(payloads)
    names = [(m.start(), m.end(), _NAME_TO_METRIC[m.group(0).lower()]) for m in _NAME_RX.finditer(answer)]
    problems: List[str] = []
    for num in _NUM_RX.finditer(answer):
        v = float(num.group(0).replace(",", "."))
        after = next((n for n in names if n[0] >= num.end()), None)
        before = next((n for n in reversed(names) if n[1] <= num.start()), None)
        if after and _NUM_THEN_NAME.match(answer[num.end():after[0]]):
            metric = after[2]
        elif before and _NAME_THEN_NUM.match(answer[before[1]:num.start()]):
            metric = before[2]
        else:
            continue
        if any(abs(v - k) < 5e-4 for k in values.get(metric, ())):
            continue
        real = sorted(m for m, ks in values.items() if any(abs(v - k) < 5e-4 for k in ks))
        if metric not in values and not real:
            continue   # a metric the tools never scored, a number from elsewhere: left to the ungrounded-number check
        problems.append(f"{num.group(0)} n'est pas {label(metric)} ({metric})"
                        + (f" : c'est {' ou '.join(f'{label(m)} ({m})' for m in real)}" if real else ""))
    return list(dict.fromkeys(problems + wrong_split(answer, payloads) + wrong_run(answer, payloads)))
