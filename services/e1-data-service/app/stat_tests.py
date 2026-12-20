"""Executable statistical tests catalog and engine for E1 (single source of truth)."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from scipy import stats


def _clean_pair(x: List[Any], y: List[Any], paired: bool = True) -> Tuple[List[float], List[float], int]:
    """Convert raw values to floats and remove invalid/missing entries."""
    dropped = 0
    if paired:
        if len(x) != len(y):
            raise ValueError(f"Les deux échantillons appariés doivent avoir la même taille ({len(x)} vs {len(y)}).")
        cx, cy = [], []
        for a, b in zip(x, y):
            try:
                fa = float(a) if a is not None and a != "" else float("nan")
                fb = float(b) if b is not None and b != "" else float("nan")
            except (TypeError, ValueError):
                fa, fb = float("nan"), float("nan")
            if math.isnan(fa) or math.isnan(fb) or math.isinf(fa) or math.isinf(fb):
                dropped += 1
            else:
                cx.append(fa)
                cy.append(fb)
        return cx, cy, dropped

    def _clean_one(vals: List[Any]) -> Tuple[List[float], int]:
        out, d = [], 0
        for v in vals:
            try:
                fv = float(v) if v is not None and v != "" else float("nan")
            except (TypeError, ValueError):
                fv = float("nan")
            if math.isnan(fv) or math.isinf(fv):
                d += 1
            else:
                out.append(fv)
        return out, d

    cx, dx = _clean_one(x)
    cy, dy = _clean_one(y)
    return cx, cy, dx + dy


def _run_pearson(x: List[Any], y: List[Any], params: Dict[str, Any], alpha: float) -> Dict[str, Any]:
    cx, cy, dropped = _clean_pair(x, y, paired=True)
    if len(cx) < 3:
        raise ValueError("Le test de Pearson nécessite au moins 3 paires valides.")
    warnings: List[str] = []
    if dropped:
        warnings.append(f"{dropped} paire(s) contenant des valeurs manquantes ou invalides ont été exclues.")
    if len(set(cx)) < 2 or len(set(cy)) < 2:
        raise ValueError("Le test de Pearson ne peut pas être calculé sur une variable constante.")
    alternative = params.get("alternative", "two-sided")
    res = stats.pearsonr(cx, cy, alternative=alternative)
    stat = float(res.statistic)
    pval = float(res.pvalue)
    reject = pval < alpha
    decision = "Reject H0" if reject else "Fail to reject H0"
    interp = (
        f"Corrélation linéaire statistiquement significative (r = {stat:.4f}, p = {pval:.4g} < {alpha}). "
        f"On rejette H0 (absence de corrélation linéaire)."
        if reject
        else f"Aucune preuve suffisante d'une corrélation linéaire (r = {stat:.4f}, p = {pval:.4g} ≥ {alpha}). "
        f"Ne pas rejeter H0 ne prouve pas que la corrélation est exactement nulle."
    )
    return {
        "statistic": round(stat, 6),
        "p_value": pval,
        "alpha": alpha,
        "decision": decision,
        "interpretation": interp,
        "sample_sizes": {"x": len(cx), "y": len(cy), "dropped": dropped},
        "warnings": warnings,
    }


def _run_spearman(x: List[Any], y: List[Any], params: Dict[str, Any], alpha: float) -> Dict[str, Any]:
    cx, cy, dropped = _clean_pair(x, y, paired=True)
    if len(cx) < 3:
        raise ValueError("Le test de Spearman nécessite au moins 3 paires valides.")
    warnings: List[str] = []
    if dropped:
        warnings.append(f"{dropped} paire(s) contenant des valeurs manquantes ou invalides ont été exclues.")
    if len(set(cx)) < 2 or len(set(cy)) < 2:
        raise ValueError("Le test de Spearman ne peut pas être calculé sur une variable constante.")
    alternative = params.get("alternative", "two-sided")
    res = stats.spearmanr(cx, cy, alternative=alternative)
    stat = float(res.statistic)
    pval = float(res.pvalue)
    reject = pval < alpha
    decision = "Reject H0" if reject else "Fail to reject H0"
    interp = (
        f"Relation monotone statistiquement significative (rho = {stat:.4f}, p = {pval:.4g} < {alpha}). "
        f"On rejette H0 (absence de corrélation monotone)."
        if reject
        else f"Aucune preuve suffisante d'une relation monotone (rho = {stat:.4f}, p = {pval:.4g} ≥ {alpha}). "
        f"Ne pas rejeter H0 ne démontre pas l'indépendance des variables."
    )
    return {
        "statistic": round(stat, 6),
        "p_value": pval,
        "alpha": alpha,
        "decision": decision,
        "interpretation": interp,
        "sample_sizes": {"x": len(cx), "y": len(cy), "dropped": dropped},
        "warnings": warnings,
    }


def _run_kendall(x: List[Any], y: List[Any], params: Dict[str, Any], alpha: float) -> Dict[str, Any]:
    cx, cy, dropped = _clean_pair(x, y, paired=True)
    if len(cx) < 3:
        raise ValueError("Le test de Kendall nécessite au moins 3 paires valides.")
    warnings: List[str] = []
    if dropped:
        warnings.append(f"{dropped} paire(s) contenant des valeurs manquantes ou invalides ont été exclues.")
    if len(set(cx)) < 2 or len(set(cy)) < 2:
        raise ValueError("Le test de Kendall ne peut pas être calculé sur une variable constante.")
    alternative = params.get("alternative", "two-sided")
    res = stats.kendalltau(cx, cy, alternative=alternative)
    stat = float(res.statistic)
    pval = float(res.pvalue)
    reject = pval < alpha
    decision = "Reject H0" if reject else "Fail to reject H0"
    interp = (
        f"Concordance ordinale statistiquement significative (tau = {stat:.4f}, p = {pval:.4g} < {alpha})."
        if reject
        else f"Aucune preuve suffisante d'une association ordinale (tau = {stat:.4f}, p = {pval:.4g} ≥ {alpha}). "
        f"Ne pas rejeter H0 ne prouve pas l'absence d'association."
    )
    return {
        "statistic": round(stat, 6),
        "p_value": pval,
        "alpha": alpha,
        "decision": decision,
        "interpretation": interp,
        "sample_sizes": {"x": len(cx), "y": len(cy), "dropped": dropped},
        "warnings": warnings,
    }


def _run_mann_whitney_u(x: List[Any], y: List[Any], params: Dict[str, Any], alpha: float) -> Dict[str, Any]:
    cx, cy, dropped = _clean_pair(x, y, paired=False)
    if len(cx) < 1 or len(cy) < 1:
        raise ValueError("Le test de Mann-Whitney U nécessite au moins 1 observation valide par groupe.")
    warnings: List[str] = []
    if dropped:
        warnings.append(f"{dropped} valeur(s) manquante(s) ou invalide(s) ont été exclues.")
    if len(cx) < 8 or len(cy) < 8:
        warnings.append("Échantillon de petite taille : une méthode exacte est recommandée si aucun ex æquo n'est présent.")
    combined = cx + cy
    if len(set(combined)) < len(combined):
        warnings.append("Des ex æquo sont présents : SciPy applique la correction pour rangs ex æquo.")
    alternative = params.get("alternative", "two-sided")
    method = params.get("method", "auto")
    use_continuity = bool(params.get("use_continuity", True))
    res = stats.mannwhitneyu(
        cx, cy, use_continuity=use_continuity, alternative=alternative, method=method
    )
    stat = float(res.statistic)
    pval = float(res.pvalue)
    reject = pval < alpha
    decision = "Reject H0" if reject else "Fail to reject H0"
    interp = (
        f"Une différence statistiquement significative entre les distributions des deux échantillons indépendants "
        f"a été détectée (U = {stat:.4f}, p = {pval:.4g} < {alpha}). "
        f"L'interprétation en termes de médianes suppose des distributions de forme comparable."
        if reject
        else f"Aucune preuve suffisante d'une différence entre les deux distributions indépendantes "
        f"(U = {stat:.4f}, p = {pval:.4g} ≥ {alpha}). Ne pas rejeter H0 ne prouve pas que les distributions sont identiques."
    )
    return {
        "statistic": round(stat, 6),
        "p_value": pval,
        "alpha": alpha,
        "decision": decision,
        "interpretation": interp,
        "sample_sizes": {"group_a": len(cx), "group_b": len(cy), "dropped": dropped},
        "warnings": warnings,
    }


def _run_wilcoxon(x: List[Any], y: List[Any], params: Dict[str, Any], alpha: float) -> Dict[str, Any]:
    cx, cy, dropped = _clean_pair(x, y, paired=True)
    if len(cx) < 1:
        raise ValueError("Le test de Wilcoxon nécessite au moins 1 paire valide.")
    diffs = [a - b for a, b in zip(cx, cy)]
    zero_diffs = sum(1 for d in diffs if d == 0)
    warnings: List[str] = []
    if dropped:
        warnings.append(f"{dropped} paire(s) contenant des valeurs manquantes ou invalides ont été exclues.")
    if zero_diffs == len(diffs):
        raise ValueError("Toutes les différences appariées sont nulles : le test de Wilcoxon ne peut pas être exécuté.")
    if zero_diffs > 0:
        warnings.append(f"{zero_diffs} différence(s) nulle(s) détectée(s) (traitées selon zero_method).")
    alternative = params.get("alternative", "two-sided")
    zero_method = params.get("zero_method", "wilcox")
    method = params.get("method", "auto")
    res = stats.wilcoxon(
        cx, cy, zero_method=zero_method, alternative=alternative, method=method
    )
    stat = float(res.statistic)
    pval = float(res.pvalue)
    reject = pval < alpha
    decision = "Reject H0" if reject else "Fail to reject H0"
    interp = (
        f"Une différence statistiquement significative a été détectée entre les mesures appariées "
        f"(W = {stat:.4f}, p = {pval:.4g} < {alpha}). "
        f"L'interprétation en termes de médiane des différences suppose la symétrie de la distribution des différences."
        if reject
        else f"Aucune preuve suffisante d'une différence entre les mesures appariées "
        f"(W = {stat:.4f}, p = {pval:.4g} ≥ {alpha}). Ne pas rejeter H0 ne prouve pas l'égalité des mesures."
    )
    return {
        "statistic": round(stat, 6),
        "p_value": pval,
        "alpha": alpha,
        "decision": decision,
        "interpretation": interp,
        "sample_sizes": {"pairs": len(cx), "zero_diffs": zero_diffs, "dropped": dropped},
        "warnings": warnings,
    }


# Single source of truth for executable statistical tests
STAT_TESTS_REGISTRY: List[Dict[str, Any]] = [
    {
        "id": "pearson",
        "name": "Pearson Correlation",
        "category": "correlation",
        "description": "Mesure l'association linéaire entre deux variables numériques continues.",
        "input_types": ["numeric", "numeric"],
        "input_labels": ["Variable X", "Variable Y"],
        "paired": True,
        "parameters": [
            {
                "name": "alternative",
                "type": "enum",
                "options": ["two-sided", "less", "greater"],
                "default": "two-sided",
                "description": "Hypothèse alternative.",
            }
        ],
        "executable": True,
        "fn": _run_pearson,
    },
    {
        "id": "spearman",
        "name": "Spearman Correlation",
        "category": "correlation",
        "description": "Mesure l'association monotone entre deux variables numériques via leurs rangs.",
        "input_types": ["numeric", "numeric"],
        "input_labels": ["Variable X", "Variable Y"],
        "paired": True,
        "parameters": [
            {
                "name": "alternative",
                "type": "enum",
                "options": ["two-sided", "less", "greater"],
                "default": "two-sided",
                "description": "Hypothèse alternative.",
            }
        ],
        "executable": True,
        "fn": _run_spearman,
    },
    {
        "id": "kendall",
        "name": "Kendall Tau Correlation",
        "category": "correlation",
        "description": "Mesure la concordance ordinale entre deux variables numériques.",
        "input_types": ["numeric", "numeric"],
        "input_labels": ["Variable X", "Variable Y"],
        "paired": True,
        "parameters": [
            {
                "name": "alternative",
                "type": "enum",
                "options": ["two-sided", "less", "greater"],
                "default": "two-sided",
                "description": "Hypothèse alternative.",
            }
        ],
        "executable": True,
        "fn": _run_kendall,
    },
    {
        "id": "mann_whitney_u",
        "name": "Mann-Whitney U Test",
        "category": "non_parametric",
        "description": "Test non paramétrique comparant deux échantillons indépendants via les rangs.",
        "input_types": ["numeric", "numeric"],
        "input_labels": ["Groupe A", "Groupe B"],
        "paired": False,
        "parameters": [
            {
                "name": "alternative",
                "type": "enum",
                "options": ["two-sided", "less", "greater"],
                "default": "two-sided",
                "description": "Hypothèse alternative.",
            },
            {
                "name": "method",
                "type": "enum",
                "options": ["auto", "asymptotic", "exact"],
                "default": "auto",
                "description": "Méthode de calcul de la p-value.",
            },
            {
                "name": "use_continuity",
                "type": "boolean",
                "default": True,
                "description": "Correction de continuité pour l'approximation normale.",
            },
        ],
        "executable": True,
        "fn": _run_mann_whitney_u,
    },
    {
        "id": "wilcoxon",
        "name": "Wilcoxon Signed-Rank Test",
        "category": "non_parametric",
        "description": "Test non paramétrique pour données appariées basé sur les rangs signés des différences.",
        "input_types": ["numeric", "numeric"],
        "input_labels": ["Échantillon avant", "Échantillon après"],
        "paired": True,
        "parameters": [
            {
                "name": "alternative",
                "type": "enum",
                "options": ["two-sided", "less", "greater"],
                "default": "two-sided",
                "description": "Hypothèse alternative.",
            },
            {
                "name": "zero_method",
                "type": "enum",
                "options": ["wilcox", "pratt", "zsplit"],
                "default": "wilcox",
                "description": "Gestion des différences nulles.",
            },
            {
                "name": "method",
                "type": "enum",
                "options": ["auto", "asymptotic", "exact"],
                "default": "auto",
                "description": "Méthode de calcul de la p-value.",
            },
        ],
        "executable": True,
        "fn": _run_wilcoxon,
    },
]

STAT_TESTS_BY_ID: Dict[str, Dict[str, Any]] = {t["id"]: t for t in STAT_TESTS_REGISTRY}


def list_stat_tests() -> List[Dict[str, Any]]:
    """Return the serializable catalog of executable statistical tests."""
    return [
        {k: v for k, v in t.items() if k != "fn"}
        for t in STAT_TESTS_REGISTRY
    ]


def run_stat_test(
    test_id: str,
    x: List[Any],
    y: List[Any],
    params: Optional[Dict[str, Any]] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Execute a registered statistical test by ID."""
    spec = STAT_TESTS_BY_ID.get(test_id)
    if spec is None:
        raise KeyError(f"Test statistique inconnu : {test_id}")
    if not (0.0 < alpha < 1.0):
        raise ValueError("Le seuil alpha doit être strictement compris entre 0 et 1.")
    fn: Callable = spec["fn"]
    result = fn(x, y, params or {}, alpha)
    return {
        "success": True,
        "test_id": spec["id"],
        "name": spec["name"],
        "category": spec["category"],
        **result,
    }


# Built-in Knowledge Base entries for Mann-Whitney U and Wilcoxon Signed-Rank
# Ensures E1 KB search always finds complete documentation even if PostgreSQL seed is not yet migrated.
BUILTIN_KB_ALGORITHMS: List[Dict[str, Any]] = [
    {
        "id": 9001,
        "name": "Mann-Whitney U Test (Wilcoxon Rank-Sum)",
        "category": "non_parametric",
        "description": (
            "Test non paramétrique comparant deux échantillons indépendants afin d'évaluer "
            "si leurs distributions diffèrent stochastiquement. Alternative au test t de Student "
            "lorsque l'hypothèse de normalité n'est pas satisfaite."
        ),
        "formula": (
            "U_1 = R_1 - \\frac{n_1(n_1 + 1)}{2},\\quad "
            "U_2 = R_2 - \\frac{n_2(n_2 + 1)}{2},\\quad "
            "U = \\min(U_1, U_2)"
        ),
        "assumptions": (
            "1. Deux échantillons indépendants.\n"
            "2. Variables au moins ordinales (ou continues).\n"
            "3. H0 : les distributions des deux populations sont identiques.\n"
            "4. H1 : les distributions diffèrent (bilatéral) ou une distribution est stochastiquement "
            "plus grande/petite (unilatéral).\n"
            "5. L'interprétation comme différence de médianes nécessite des distributions de forme comparable."
        ),
        "limitations": (
            "Ne teste pas directement l'égalité des médianes si les formes (variance, asymétrie) diffèrent fortement. "
            "En présence d'ex æquo, des rangs moyens sont attribués et une correction de variance est appliquée "
            "dans l'approximation normale. Implémentation : scipy.stats.mannwhitneyu()."
        ),
        "implementation_status": "IMPLEMENTED",
        "python_module": "scipy.stats",
        "python_function": "mannwhitneyu",
        "reference_source_file": "services/e1-data-service/app/stat_tests.py",
        "reference_document_id": None,
        "test_case_count": 2,
    },
    {
        "id": 9002,
        "name": "Wilcoxon Signed-Rank Test",
        "category": "non_parametric",
        "description": (
            "Test non paramétrique pour données appariées évaluant si la distribution des différences "
            "paires (x_i - y_i) est centrée autour de zéro. Alternative au test t apparié."
        ),
        "formula": (
            "d_i = x_i - y_i,\\quad "
            "W^+ = \\sum_{d_i > 0} \\mathrm{rang}(|d_i|),\\quad "
            "W^- = \\sum_{d_i < 0} \\mathrm{rang}(|d_i|),\\quad "
            "W = \\min(W^+, W^-)"
        ),
        "assumptions": (
            "1. Observations appariées (mesures avant/après ou paires liées).\n"
            "2. Différences d_i calculables sur une échelle au moins ordinale/intervalle.\n"
            "3. H0 : la distribution des différences est symétrique autour de 0.\n"
            "4. H1 : la distribution des différences est décalée par rapport à 0.\n"
            "5. La symétrie des différences est requise pour l'interprétation usuelle en termes de médiane."
        ),
        "limitations": (
            "Les différences nulles (d_i = 0) sont écartées par défaut (zero_method='wilcox') ou traitées selon "
            "'pratt'/'zsplit'. En cas d'ex æquo sur |d_i|, des rangs moyens sont attribués. "
            "Implémentation : scipy.stats.wilcoxon()."
        ),
        "implementation_status": "IMPLEMENTED",
        "python_module": "scipy.stats",
        "python_function": "wilcoxon",
        "reference_source_file": "services/e1-data-service/app/stat_tests.py",
        "reference_document_id": None,
        "test_case_count": 2,
    },
]
