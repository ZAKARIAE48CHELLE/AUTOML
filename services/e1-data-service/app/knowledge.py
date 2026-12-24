"""Read-only access to the E1 knowledge base (tables `documents`, `algorithms` and `test_cases`, loaded from
e1_knowledge_base_postgresql.sql). The tables are optional: when absent, the knowledge base is empty."""
import datetime
import json
from typing import Any, Dict, List

from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection

DOC_COLS = ("id", "title", "category", "source_file", "content", "created_at")
ALGO_COLS = ("id", "name", "category", "description", "formula", "assumptions", "limitations",
             "implementation_status", "python_module", "python_function")
CASE_COLS = ("id", "algorithm_id", "test_name", "test_category", "input_data", "expected_result",
             "tolerance_absolute", "tolerance_relative", "reference_source", "difficulty", "enabled")


# Built-in Knowledge Base entries for Mann-Whitney U and Wilcoxon Signed-Rank
# added to a loaded knowledge base that does not document them yet.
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
    },
]


def _json(v: Any, raw: bool) -> Any:
    # Postgres jsonb is already decoded (the stored string "NaN" arrives as "NaN" and must stay a string);
    # only SQLite hands back raw JSON text.
    return json.loads(v) if raw and isinstance(v, str) else v


def load_documents(conn: Connection) -> List[Dict[str, Any]]:
    tables = set(inspect(conn).get_table_names())
    if "documents" not in tables:
        return []
    out: List[Dict[str, Any]] = []
    for r in conn.execute(text(f"SELECT {', '.join(DOC_COLS)} FROM documents ORDER BY category, id")):
        d = dict(zip(DOC_COLS, r))
        if isinstance(d.get("created_at"), (datetime.datetime, datetime.date)):
            d["created_at"] = d["created_at"].isoformat()
        out.append(d)
    return out


def load_algorithms(conn: Connection) -> List[Dict[str, Any]]:
    tables = set(inspect(conn).get_table_names())
    if "algorithms" not in tables:
        return []
    algos = [dict(zip(ALGO_COLS, r)) for r in conn.execute(
        text(f"SELECT {', '.join(ALGO_COLS)} FROM algorithms ORDER BY category, name"))]
    by_id = {a["id"]: {**a, "test_cases": []} for a in algos}
    raw = conn.dialect.name == "sqlite"
    if "test_cases" in tables:
        for r in conn.execute(text(f"SELECT {', '.join(CASE_COLS)} FROM test_cases ORDER BY algorithm_id, id")):
            c = dict(zip(CASE_COLS, r))
            c["input_data"], c["expected_result"] = _json(c["input_data"], raw), _json(c["expected_result"], raw)
            c["enabled"] = bool(c["enabled"])
            if c["algorithm_id"] in by_id:
                by_id[c["algorithm_id"]]["test_cases"].append(c)
    names = " ".join(a["name"].lower() for a in algos)
    extra = [{**b, "test_cases": []} for b, key in zip(BUILTIN_KB_ALGORITHMS, ("mann-whitney", "signed-rank")) if key not in names]
    return list(by_id.values()) + extra
