"""Normalized model-name and hyperparameter grounding checks for E3 assistant answers.

Catches:
1. Out-of-catalog / ungrounded ML model names (with normalization: XGBoost == xgboost,
   Random Forest == random_forest == Forêt aléatoire; SVM/SVC kept strictly separate from one_class_svm).
2. Out-of-range or invalid-enum hyperparameter values against the catalog `params_schema` returned
   in this turn's tool results (or grounded models from `contracts.MODEL_BY_ID`).

Negation-safe: honest refusals such as "AdaBoost n'est pas dans le catalogue" or
"Je ne recommande pas AdaBoost" are never falsely flagged.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

from .contracts import contracts


def _fold(text: str) -> str:
    """Accent-free, case-folded text."""
    return "".join(c for c in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(c)).lower()


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", _fold(text)).strip("_")
    return s


# Explicit canonical aliases (accent-folded slug -> canonical model_id).
# IMPORTANT: "svm" / "svc" / "support_vector_machine" stay strictly separate from "one_class_svm".
_STATIC_ALIASES: Dict[str, str] = {
    "xgboost": "xgboost",
    "xgb": "xgboost",
    "random_forest": "random_forest",
    "random_forest_classifier": "random_forest",
    "random_forest_regressor": "random_forest",
    "foret_aleatoire": "random_forest",
    "forets_aleatoires": "random_forest",
    "logistic_regression": "logistic_regression",
    "regression_logistique": "logistic_regression",
    "gradient_boosting": "gradient_boosting",
    "gradient_boosted_trees": "gradient_boosting",
    "lightgbm": "lightgbm",
    "lgbm": "lightgbm",
    "catboost": "catboost",
    "knn": "knn",
    "k_nn": "knn",
    "k_plus_proches_voisins": "knn",
    "k_nearest_neighbors": "knn",
    "linear_regression": "linear_regression",
    "regression_lineaire": "linear_regression",
    "ridge": "ridge",
    "regression_ridge": "ridge",
    "mlp": "mlp",
    "perceptron_multicouche": "mlp",
    "tabnet": "tabnet",
    "autogluon": "autogluon_tabular",
    "autogluon_tabular": "autogluon_tabular",
    "kmeans": "kmeans",
    "k_means": "kmeans",
    "gaussian_mixture": "gaussian_mixture",
    "melange_gaussien": "gaussian_mixture",
    "dbscan": "dbscan",
    "agglomerative": "agglomerative",
    "classification_hierarchique": "agglomerative",
    "isolation_forest": "isolation_forest",
    "local_outlier_factor": "local_outlier_factor",
    "one_class_svm": "one_class_svm",
    "svm_a_une_classe": "one_class_svm",
    "seasonal_naive": "seasonal_naive",
    "naif_saisonnier": "seasonal_naive",
    "exponential_smoothing": "exponential_smoothing",
    "lissage_exponentiel": "exponential_smoothing",
    "arima": "arima",
    "gbm_lag_regressor": "gbm_lag_regressor",
    "hog_svm": "hog_svm",
    "tfidf_linear": "tfidf_linear",
    "distilbert_finetune": "distilbert_finetune",
    "resnet18_transfer": "resnet18_transfer",
    "efficientnet_transfer": "efficientnet_transfer",
    "item_knn": "item_knn",
    "als": "als",
    "ncf": "ncf",
    # Separate from one_class_svm:
    "svm": "svm",
    "svc": "svm",
    "support_vector_machine": "svm",
    # Common out-of-catalog ML models that small LLMs frequently hallucinate:
    "adaboost": "adaboost",
    "ada_boost": "adaboost",
    "extra_trees": "extra_trees",
    "extratrees": "extra_trees",
    "decision_tree": "decision_tree",
    "arbre_de_decision": "decision_tree",
    "arbres_de_decision": "decision_tree",
    "naive_bayes": "naive_bayes",
    "lasso": "lasso",
    "regression_lasso": "lasso",
    "elasticnet": "elasticnet",
    "elastic_net": "elasticnet",
    "quantumboostx": "quantumboostx",
}

# Build dynamic alias map including every model id & label in contracts.MODELS
_ALIAS_MAP: Dict[str, str] = dict(_STATIC_ALIASES)
for _m in contracts.MODELS:
    _mid = _m["id"]
    _ALIAS_MAP[_slug(_mid)] = _mid
    if _m.get("label"):
        # Strip parenthetical notes like "(G-DL)" or "(référence)"
        _clean_label = re.sub(r"\([^)]*\)", "", _m["label"]).strip()
        if _clean_label and len(_slug(_clean_label)) >= 3:
            _ALIAS_MAP.setdefault(_slug(_clean_label), _mid)


def normalize_model_name(name: str) -> str:
    """Normalize a model display name or ID to its canonical snake_case identifier.

    Examples:
      XGBoost / xgboost -> xgboost
      Random Forest / random_forest / Forêt aléatoire -> random_forest
      SVM / SVC -> svm (kept strictly separate from one_class_svm)
    """
    s = _slug(name)
    return _ALIAS_MAP.get(s, s)


# Regex built from all known aliases, longest first so "one_class_svm" / "svm a une classe" / "hog_svm"
# always match before "svm", and "random_forest_regressor" matches before "random_forest".
def _alias_pattern(slug: str) -> str:
    return r"[\s_-]+".join(re.escape(part) for part in slug.split("_"))


_SORTED_ALIASES = sorted(_ALIAS_MAP.keys(), key=lambda s: (-len(s), s))
_MODEL_RE = re.compile(
    r"(?<![a-z0-9_])(" + "|".join(_alias_pattern(a) for a in _SORTED_ALIASES) + r")(?![a-z0-9_])"
)
# Also catch invented *Boost* / *Classifier / *Regressor names (e.g. QuantumBoostX, SuperClassifier)
_INVENTED_MODEL_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9]*(?:Boost[A-Za-z0-9]*|Classifier|Regressor))\b"
)

_NEG_BEFORE = re.compile(
    r"(?:\bn['’]|\bne\b|\bpas\b|\baucune?\b|\bjamais\b|\bsans\b|\bhors\b|\babsente?s?\b|\bindisponible\b)"
    r"[^.;:!?\n]{0,30}$",
    re.IGNORECASE,
)
_NEG_AFTER = re.compile(
    r"^[^.;:!?\n]{0,30}(?:\bn['’]est\s+(?:donc\s+)?pas\b|\bn['’]existe\s+(?:donc\s+)?pas\b"
    r"|\bne\s+figure\s+pas\b|\bn['’]est\s+pas\s+(?:pr[eé]sent|r[eé]pertori[eé]|disponible|dans)\b"
    r"|\babsente?s?\b|\bindisponible\b|\bnon\s+disponible\b|\bintrouvable\b|\binconnu[e]?s?\b"
    r"|\bpas\s+dans\s+(?:le\s+catalogue|la\s+base)\b"
    r"|\bpas\s+(?:disponible|pris\s+en\s+charge|support[eé]e?|autoris[eé]e?)\b|\brefus[eé]e?\b)",
    re.IGNORECASE,
)


def _is_negated(folded_before: str, folded_after: str) -> bool:
    return bool(_NEG_BEFORE.search(folded_before) or _NEG_AFTER.search(folded_after))


def models_in(text: str, *, skip_negated: bool = True) -> List[str]:
    """Return canonical normalized model IDs mentioned in `text` (optionally skipping negated mentions)."""
    if not text:
        return []
    folded = _fold(text)
    found: List[str] = []
    occupied: List[Tuple[int, int]] = []

    def overlaps(a: int, b: int) -> bool:
        return any(not (b <= s or a >= e) for s, e in occupied)

    for m in _MODEL_RE.finditer(folded):
        s, e = m.start(), m.end()
        if overlaps(s, e):
            continue
        occupied.append((s, e))
        if skip_negated and _is_negated(folded[:s], folded[e:]):
            continue
        canon = normalize_model_name(m.group(0))
        if canon and canon not in found:
            found.append(canon)

    # Catch invented *Boost* / *Classifier / *Regressor names not already matched above
    for m in _INVENTED_MODEL_RE.finditer(text):
        s, e = m.start(), m.end()
        canon = normalize_model_name(m.group(1))
        if canon in _ALIAS_MAP.values():
            continue
        if skip_negated and _is_negated(_fold(text[:s]), _fold(text[e:])):
            continue
        if canon and canon not in found:
            found.append(canon)

    return found


def ungrounded_models(answer: str, known_text: str) -> List[str]:
    """Canonical model names affirmatively mentioned in `answer` that do not appear in `known_text`."""
    mentioned = models_in(answer, skip_negated=True)
    if not mentioned:
        return []
    known = set(models_in(known_text, skip_negated=False))
    return [m for m in mentioned if m not in known]


# ------------------------------------------------------------------ hyperparameter grounding
# Collect all catalog hyperparameter names from contracts.MODELS
_ALL_CATALOG_PARAMS: Set[str] = set()
for _m in contracts.MODELS:
    _props = ((_m.get("params_schema") or {}).get("properties") or {})
    _ALL_CATALOG_PARAMS.update(_props.keys())

# Multi-char params match case-insensitively; single-char params (C, p, d, q) require exact case + "="
_MULTI_PARAMS = sorted((p for p in _ALL_CATALOG_PARAMS if len(p) > 1), key=len, reverse=True)
_SINGLE_PARAMS = sorted(p for p in _ALL_CATALOG_PARAMS if len(p) == 1)

_PARAM_ASSIGN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(p) for p in _MULTI_PARAMS) + r")"
    r"\s*(?:=|:)\s*(`[^`]+`|\"[^\"]+\"|'[^']+'|-?\d+(?:[.,]\d+)?|[A-Za-z_][\w-]*)",
    re.IGNORECASE,
)
_SINGLE_PARAM_ASSIGN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(p) for p in _SINGLE_PARAMS) + r")"
    r"\s*=\s*(-?\d+(?:[.,]\d+)?)",
)


def _as_float(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def _allowed_param_schemas(tool_payloads: List[Dict[str, Any]], known_text: str) -> Dict[str, List[Dict[str, Any]]]:
    """Map param_name (lowercase) -> list of allowed schema dicts from tool outputs and grounded catalog models."""
    schemas: Dict[str, List[Dict[str, Any]]] = {}

    def add_props(props: Dict[str, Any]) -> None:
        for k, spec in (props or {}).items():
            if isinstance(spec, dict):
                schemas.setdefault(k.lower(), []).append(spec)

    for payload in tool_payloads or []:
        if not isinstance(payload, dict):
            continue
        # recommend_models output: {"models": [{"hyperparameters": {...}}]}
        for m in payload.get("models") or []:
            if isinstance(m, dict):
                if isinstance(m.get("hyperparameters"), dict):
                    add_props(m["hyperparameters"])
                elif isinstance(m.get("params_schema"), dict):
                    add_props((m["params_schema"] or {}).get("properties") or {})
        # get_admin_declaration output: {"params_schema": {...}}
        if isinstance(payload.get("params_schema"), dict):
            add_props((payload["params_schema"] or {}).get("properties") or {})

    # Also include schemas of catalog models that are grounded in known_text
    for canon in models_in(known_text, skip_negated=False):
        m = contracts.MODEL_BY_ID.get(canon)
        if m:
            add_props((m.get("params_schema") or {}).get("properties") or {})

    return schemas


def is_known_untrainable_model(canon: str) -> bool:
    """True when `canon` is a known ML model name not trainable in E2's base catalog."""
    return canon in _STATIC_ALIASES.values() and canon not in contracts.MODEL_BY_ID


def _matches_schema(raw_val: str, spec: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    clean = raw_val.strip().strip("`\"'")
    if "enum" in spec:
        allowed = [str(x) for x in spec["enum"]]
        if clean in allowed:
            return True, None
        return False, f"valeur non autorisée, choix possibles : {', '.join(allowed)}"
    t = spec.get("type")
    if t in ("integer", "number"):
        v = _as_float(clean)
        if v is None:
            return False, f"valeur numérique attendue ({t})"
        mn, mx = spec.get("minimum"), spec.get("maximum")
        if (mn is not None and v < mn) or (mx is not None and v > mx):
            return False, f"dépasse la limite du catalogue ([{mn}], [{mx}])"
        return True, None
    return True, None


def _extract_param_assignments(answer: str) -> List[Tuple[str, str, int, int]]:
    out: List[Tuple[str, str, int, int]] = []
    for rx in (_PARAM_ASSIGN_RE, _SINGLE_PARAM_ASSIGN_RE):
        for m in rx.finditer(answer or ""):
            out.append((m.group(1), m.group(2), m.start(), m.end()))
    return out


def ungrounded_hyperparams(answer: str, tool_payloads: List[Dict[str, Any]], known_text: str) -> List[str]:
    """Hyperparameter assignments in `answer` whose name is unknown or value is outside catalog bounds/enum."""
    assigns = _extract_param_assignments(answer)
    if not assigns:
        return []
    folded = _fold(answer)
    schemas = _allowed_param_schemas(tool_payloads, known_text)
    bad: List[str] = []
    for pname, raw_val, start, end in assigns:
        if _is_negated(_fold(answer[:start]), _fold(answer[end:])):
            continue
        specs = schemas.get(pname.lower())
        if not specs:
            # Single-letter names (p, d, q, C) appear in stats prose ("p = 0.0001"); only check them
            # when a model owning that parameter (e.g. arima, logistic_regression) is in scope.
            if len(pname) == 1:
                continue
            bad.append(f"{pname}={raw_val} (paramètre absent du catalogue)")
            continue
        reasons = []
        ok = False
        for sp in specs:
            valid, reason = _matches_schema(raw_val, sp)
            if valid:
                ok = True
                break
            if reason:
                reasons.append(reason)
        if not ok:
            reason = reasons[0] if reasons else "valeur invalide"
            if reason.startswith("dépasse "):
                bad.append(f"{pname}={raw_val} {reason}")
            else:
                bad.append(f"{pname}={raw_val} : {reason}")
    return list(dict.fromkeys(bad))


def format_grounding_fallback(bad_models: List[str], bad_params: List[str]) -> str:
    """Build a cause-specific French fallback message:
    - Out-of-range / invalid-enum params: exact catalog limit or allowed enum choices
    - Known ML models absent from E2: '<model> n'est pas entraînable dans E2 actuellement'
    - Truly unknown names/params: 'non vérifié'
    """
    lines: List[str] = []
    not_trainable = [m for m in bad_models if is_known_untrainable_model(m)]
    unverified_models = [m for m in bad_models if not is_known_untrainable_model(m)]

    for m in not_trainable:
        lines.append(f"{m} n'est pas entraînable dans E2 actuellement.")
    if unverified_models:
        lines.append(f"Modèle(s) non vérifié(s) dans le catalogue : {', '.join(unverified_models)}.")

    range_or_enum = [p for p in bad_params if "dépasse la limite" in p or "valeur non autorisée" in p]
    unverified_params = [p for p in bad_params if p not in range_or_enum]
    for p in range_or_enum:
        lines.append(f"{p}.")
    if unverified_params:
        lines.append(f"Paramètre(s) non vérifié(s) : {', '.join(unverified_params)}.")

    return " ".join(lines)


def grounded_hyperparam_numbers(answer: str, tool_payloads: List[Dict[str, Any]], known_text: str) -> List[str]:
    """Numeric hyperparameter values in `answer` that are valid against catalog bounds (exempt from number check)."""
    assigns = _extract_param_assignments(answer)
    if not assigns:
        return []
    schemas = _allowed_param_schemas(tool_payloads, known_text)
    valid_nums: List[str] = []
    for pname, raw_val, _, _ in assigns:
        specs = schemas.get(pname.lower()) or []
        clean = raw_val.strip().strip("`\"'")
        if _as_float(clean) is None:
            continue
        if any(_matches_schema(raw_val, sp)[0] for sp in specs):
            valid_nums.append(clean)
    return valid_nums


# ------------------------------------------------------------------ statistical test grounding
# E1's runnable stat-test catalog (mirrors services/e1-data-service/app/stat_tests.py TESTS
# and services/e3-assistant-service/app/tools/admin_tools.py BUILT_IN_TESTS).
RUNNABLE_STAT_TESTS: Set[str] = {
    "anova",
    "kruskal_wallis",
    "t_test",
    "mann_whitney",
    "chi2",
    "pearson",
    "spearman",
    "shapiro_wilk",
    "ks",
}

_STAT_TEST_ALIASES: Dict[str, str] = {
    # Runnable in E1 (stat_tests.py TESTS + ALIASES)
    "anova": "anova",
    "one_way_anova": "anova",
    "anova_a_un_facteur": "anova",
    "anova_a_une_voie": "anova",
    "analyse_de_variance": "anova",
    "kruskal_wallis": "kruskal_wallis",
    "kruskal": "kruskal_wallis",
    "t_de_student": "t_test",
    "t_de_welch": "t_test",
    "test_t_de_welch": "t_test",
    "test_t_de_student": "t_test",
    "t_test": "t_test",
    "ttest": "t_test",
    "student": "t_test",
    "welch": "t_test",
    "mann_whitney_u": "mann_whitney",
    "mann_whitney": "mann_whitney",
    "mannwhitney": "mann_whitney",
    "wilcoxon_mann_whitney": "mann_whitney",
    "wilcoxon_rank_sum": "mann_whitney",
    "khi_deux": "chi2",
    "chi_deux": "chi2",
    "chi_square": "chi2",
    "chi_squared": "chi2",
    "chi2": "chi2",
    "khi2": "chi2",
    "pearson": "pearson",
    "spearman": "spearman",
    "shapiro_wilk": "shapiro_wilk",
    "shapiro": "shapiro_wilk",
    "kolmogorov_smirnov": "ks",
    # Non-runnable statistical tests (only grounded if returned by search_knowledge)
    "wilcoxon": "wilcoxon",
    "levene": "levene",
    "bartlett": "bartlett",
    "friedman": "friedman",
    "mcnemar": "mcnemar",
    "dunn": "dunn",
    "tukey": "tukey",
    "anderson_darling": "anderson_darling",
    "jarque_bera": "jarque_bera",
    "durbin_watson": "durbin_watson",
    "dickey_fuller": "dickey_fuller",
    "granger": "granger",
    "kendall": "kendall",
    "hosmer_lemeshow": "hosmer_lemeshow",
    "test_de_little": "little_mcar",
    "mcar_de_little": "little_mcar",
}

_STAT_SORTED = sorted(_STAT_TEST_ALIASES.keys(), key=lambda s: (-len(s), s))
_STAT_TEST_RE = re.compile(
    r"(?<![a-z0-9_])(" + "|".join(_alias_pattern(k) for k in _STAT_SORTED) + r")(?![a-z0-9_])"
)


def normalize_stat_test_name(name: str) -> str:
    s = _slug(name)
    return _STAT_TEST_ALIASES.get(s, s)


def stat_tests_in(text: str, *, skip_negated: bool = True) -> List[str]:
    """Canonical statistical test names mentioned in `text` (negation-safe)."""
    if not text:
        return []
    folded = _fold(text)
    found: List[str] = []
    occupied: List[Tuple[int, int]] = []
    for m in _STAT_TEST_RE.finditer(folded):
        s, e = m.start(), m.end()
        if any(not (e <= a or s >= b) for a, b in occupied):
            continue
        occupied.append((s, e))
        if skip_negated and _is_negated(folded[:s], folded[e:]):
            continue
        canon = normalize_stat_test_name(m.group(0))
        if canon and canon not in found:
            found.append(canon)
    return found


def ungrounded_stat_tests(answer: str, chunk_text: str, *, allow_runnable: bool = True) -> List[str]:
    """Statistical test names affirmatively mentioned in `answer` that appear neither in retrieved
    `search_knowledge` chunks (this turn) nor in E1's runnable stat-test catalog."""
    mentioned = stat_tests_in(answer, skip_negated=True)
    if not mentioned:
        return []
    grounded = set(stat_tests_in(chunk_text, skip_negated=False))
    if allow_runnable:
        grounded |= RUNNABLE_STAT_TESTS
    return [t for t in mentioned if t not in grounded]


def format_stat_test_fallback(answer: str, bad_tests: List[str]) -> str:
    """Explain which test(s) are not in the KB and keep only the grounded sentences of `answer`."""
    bad_set = set(bad_tests)
    header = " ".join(f"{t} n'est pas dans ma base de connaissances." for t in bad_tests)
    kept: List[str] = []
    for line in (answer or "").splitlines():
        if not line.strip():
            continue
        # Split line into sentences so we keep grounded sentences even on the same line
        parts = re.split(r"(?<=[.!?])\s+", line.strip())
        good_parts = [p for p in parts if not (set(stat_tests_in(p, skip_negated=True)) & bad_set)]
        if good_parts:
            kept.append(" ".join(good_parts))
    return (header + "\n\n" + "\n".join(kept)) if kept else header
