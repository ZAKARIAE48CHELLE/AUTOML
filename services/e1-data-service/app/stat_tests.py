"""Statistical tests run on a dataset version (all rows of the stored file).

Admin "tests" declarations are a name + formula; this registry is the code that executes the common ones.
A declared test is matched by its id or name (accents/case ignored) against ALIASES.
Only aggregates leave E1: statistic, p-value, degrees of freedom, group sizes and means.
"""
from __future__ import annotations

import math
import unicodedata
from typing import Any, Dict, List, Optional

ALPHA = 0.05

# test key -> (label, what is needed, H0)
TESTS: Dict[str, Dict[str, str]] = {
    "anova": {"label": "ANOVA à un facteur", "needs": "value (numérique) + group (catégorielle)",
              "h0": "les moyennes de value sont égales dans tous les groupes"},
    "kruskal": {"label": "Kruskal-Wallis", "needs": "value (numérique) + group (catégorielle)",
                "h0": "les distributions de value sont identiques dans tous les groupes"},
    "ttest": {"label": "Test t de Welch (2 groupes)", "needs": "value (numérique) + group (exactement 2 modalités)",
              "h0": "les moyennes des deux groupes sont égales"},
    "mannwhitney": {"label": "Mann-Whitney U (2 groupes)", "needs": "value (numérique) + group (exactement 2 modalités)",
                    "h0": "les deux groupes ont la même distribution"},
    "chi2": {"label": "Khi-deux d'indépendance", "needs": "x et y (catégorielles)",
             "h0": "x et y sont indépendantes"},
    "pearson": {"label": "Corrélation de Pearson", "needs": "x et y (numériques)",
                "h0": "pas de corrélation linéaire entre x et y"},
    "spearman": {"label": "Corrélation de Spearman", "needs": "x et y (numériques)",
                 "h0": "pas de corrélation monotone entre x et y"},
    "shapiro": {"label": "Shapiro-Wilk", "needs": "value (numérique)",
                "h0": "value suit une loi normale"},
    "ks": {"label": "Kolmogorov-Smirnov (normalité)", "needs": "value (numérique)",
           "h0": "value suit une loi normale (paramètres estimés)"},
}

ALIASES = {
    "anova": "anova", "anova_one_way": "anova", "one_way_anova": "anova", "f_test": "anova", "analyse_de_variance": "anova",
    "kruskal": "kruskal", "kruskal_wallis": "kruskal",
    "ttest": "ttest", "t_test": "ttest", "student": "ttest", "welch": "ttest", "test_t": "ttest",
    "mannwhitney": "mannwhitney", "mann_whitney": "mannwhitney", "mann_whitney_u": "mannwhitney", "wilcoxon_rank_sum": "mannwhitney",
    "chi2": "chi2", "chi_square": "chi2", "chi_squared": "chi2", "khi2": "chi2", "khi_deux": "chi2", "chi_deux": "chi2",
    "pearson": "pearson", "correlation": "pearson", "correlation_pearson": "pearson",
    "spearman": "spearman", "correlation_spearman": "spearman",
    "shapiro": "shapiro", "shapiro_wilk": "shapiro",
    "ks": "ks", "kolmogorov_smirnov": "ks", "kolmogorov": "ks",
}


class StatTestError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _slug(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c)).lower()
    out = "".join(c if c.isalnum() else "_" for c in s)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def resolve(test_id: str, name: Optional[str] = None) -> Optional[str]:
    """Registry key for a declared test (id, then name, then any alias contained in them)."""
    for cand in (_slug(test_id), _slug(name or "")):
        if cand in ALIASES:
            return ALIASES[cand]
    for cand in (_slug(test_id), _slug(name or "")):
        for alias in sorted(ALIASES, key=len, reverse=True):
            if cand and alias in cand:
                return ALIASES[alias]
    return None


def _num(v: Any) -> Optional[float]:
    if v is None or v == "" or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _r(x: float, nd: int = 6) -> Optional[float]:
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _need(cols: Dict[str, str], name: Optional[str], role: str, kinds: tuple) -> str:
    if not name:
        raise StatTestError("STAT_COLUMN_REQUIRED", f"Colonne « {role} » requise.")
    if name not in cols:
        raise StatTestError("STAT_UNKNOWN_COLUMN", f"Colonne inconnue : {name} (colonnes : {', '.join(cols)}).")
    if kinds and cols[name] not in kinds:
        raise StatTestError("STAT_DTYPE_MISMATCH", f"{name} est de type {cols[name]} ; attendu : {', '.join(kinds)}.")
    return name


NUMERIC = ("int", "float")
CATEGORICAL = ("category", "string", "bool", "int")


def _groups(rows: List[Dict[str, Any]], value: str, group: str) -> Dict[str, List[float]]:
    g: Dict[str, List[float]] = {}
    for r in rows:
        v, k = _num(r.get(value)), r.get(group)
        if v is None or k is None or k == "":
            continue
        g.setdefault(str(k), []).append(v)
    return g


def run(key: str, rows: List[Dict[str, Any]], schema: List[Dict[str, Any]], *, value: Optional[str] = None,
        group: Optional[str] = None, x: Optional[str] = None, y: Optional[str] = None,
        alpha: float = ALPHA) -> Dict[str, Any]:
    from scipy import stats  # imported lazily: only this route needs scipy

    if key not in TESTS:
        raise StatTestError("STAT_NOT_IMPLEMENTED", f"Aucune implémentation pour « {key} ».")
    cols = {c["name"]: c["dtype"] for c in schema}
    # Callers (an LLM) often mix up the roles: fill each role from the other arguments when it is missing.
    given = [c for c in (value, group, x, y) if c]
    if key in ("anova", "kruskal", "ttest", "mannwhitney", "shapiro", "ks"):
        value = value or next((c for c in given if c != group and cols.get(c) in NUMERIC), None)
        group = group or next((c for c in given if c != value), None)
    else:
        x = x or next((c for c in given if c != y), None)
        y = y or next((c for c in given if c != x), None)
    out: Dict[str, Any] = {"test": key, "label": TESTS[key]["label"], "h0": TESTS[key]["h0"], "alpha": alpha}
    details: Dict[str, Any] = {}

    if key in ("anova", "kruskal", "ttest", "mannwhitney"):
        value = _need(cols, value, "value", NUMERIC)
        group = _need(cols, group, "group", CATEGORICAL)
        g = {k: v for k, v in _groups(rows, value, group).items() if len(v) >= 2}
        if key in ("ttest", "mannwhitney") and len(g) != 2:
            raise StatTestError("STAT_GROUPS", f"{TESTS[key]['label']} demande exactement 2 groupes ; {group} en a {len(g)}.")
        if len(g) < 2:
            raise StatTestError("STAT_GROUPS", f"Il faut au moins 2 groupes d'au moins 2 valeurs dans {group}.")
        if len(g) > 50:
            raise StatTestError("STAT_GROUPS", f"{group} a {len(g)} modalités : trop pour un test entre groupes.")
        samples = list(g.values())
        if key == "anova":
            res = stats.f_oneway(*samples)
            n = sum(len(s) for s in samples)
            details["df_between"], details["df_within"] = len(samples) - 1, n - len(samples)
        elif key == "kruskal":
            res = stats.kruskal(*samples)
            details["df"] = len(samples) - 1
        elif key == "ttest":
            res = stats.ttest_ind(*samples, equal_var=False)
        else:
            res = stats.mannwhitneyu(*samples, alternative="two-sided")
        details["groups"] = [{"group": k, "n": len(v), "mean": _r(sum(v) / len(v), 4)} for k, v in sorted(g.items())]
        out.update(columns={"value": value, "group": group}, n=sum(len(s) for s in samples))
    elif key == "chi2":
        x = _need(cols, x, "x", CATEGORICAL)
        y = _need(cols, y, "y", CATEGORICAL)
        pairs = [(str(r.get(x)), str(r.get(y))) for r in rows if r.get(x) not in (None, "") and r.get(y) not in (None, "")]
        xs, ys = sorted({a for a, _ in pairs}), sorted({b for _, b in pairs})
        if len(xs) < 2 or len(ys) < 2:
            raise StatTestError("STAT_GROUPS", "Chaque colonne doit avoir au moins 2 modalités.")
        if len(xs) * len(ys) > 2500:
            raise StatTestError("STAT_GROUPS", "Tableau de contingence trop grand (> 2500 cases).")
        table = [[0] * len(ys) for _ in xs]
        ix, iy = {a: i for i, a in enumerate(xs)}, {b: i for i, b in enumerate(ys)}
        for a, b in pairs:
            table[ix[a]][iy[b]] += 1
        stat, p, dof, expected = stats.chi2_contingency(table)
        res = (stat, p)
        details["df"] = int(dof)
        details["low_expected_cells"] = int(sum(1 for row in expected for e in row if e < 5))
        n = len(pairs)
        k = min(len(xs), len(ys)) - 1
        details["cramers_v"] = _r(math.sqrt(stat / (n * k)) if n and k else 0.0, 4)
        out.update(columns={"x": x, "y": y}, n=n)
    elif key in ("pearson", "spearman"):
        x = _need(cols, x, "x", NUMERIC)
        y = _need(cols, y, "y", NUMERIC)
        pairs = [(a, b) for a, b in ((_num(r.get(x)), _num(r.get(y))) for r in rows) if a is not None and b is not None]
        if len(pairs) < 3:
            raise StatTestError("STAT_TOO_FEW", "Au moins 3 paires de valeurs sont nécessaires.")
        a, b = [p[0] for p in pairs], [p[1] for p in pairs]
        res = stats.pearsonr(a, b) if key == "pearson" else stats.spearmanr(a, b)
        out.update(columns={"x": x, "y": y}, n=len(pairs))
    else:  # shapiro, ks
        value = _need(cols, value, "value", NUMERIC)
        vals = [v for v in (_num(r.get(value)) for r in rows) if v is not None]
        if len(vals) < 3:
            raise StatTestError("STAT_TOO_FEW", "Au moins 3 valeurs sont nécessaires.")
        if key == "shapiro":
            if len(vals) > 5000:
                details["note"] = "Shapiro-Wilk calculé sur les 5000 premières valeurs."
                vals = vals[:5000]
            res = stats.shapiro(vals)
        else:
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) or 1.0
            res = stats.kstest(vals, "norm", args=(m, sd))
        out.update(columns={"value": value}, n=len(vals))

    stat, p = float(res[0]), float(res[1])
    h0 = TESTS[key]["h0"].replace("de value", f"de {value}").replace("value suit", f"{value} suit")
    h0 = h0.replace("entre x et y", f"entre {x} et {y}").replace("x et y sont", f"{x} et {y} sont")
    out["h0"] = h0
    out.update(statistic=_r(stat), p_value=_r(p, 10) if p >= 1e-10 else p, details=details,
               reject_h0=bool(p < alpha),
               decision=(f"p = {p:.4g} < {alpha} : on rejette H0 ({h0})." if p < alpha
                         else f"p = {p:.4g} ≥ {alpha} : on ne rejette pas H0 ({h0})."))
    return out
