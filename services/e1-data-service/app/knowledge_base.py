"""Knowledge base queries and tabular preprocessing preview helpers for E1."""
import math
import statistics
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.orm import Session

from .stat_tests import BUILTIN_KB_ALGORITHMS


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None


def apply_preview_steps(
    schema_cols: List[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    steps: List[Dict[str, Any]],
    limit: int = 10,
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply E1 preprocessing steps to sample rows for live before/after preview."""
    sample_before = [dict(r) for r in rows[:limit]]
    if not rows:
        cols_meta = [{"name": c["name"], "dtype": c["dtype"]} for c in schema_cols]
        return cols_meta, [], []

    # Work on all preview rows for statistics, then slice to `limit` at the end
    work_rows = [dict(r) for r in rows]
    col_types: Dict[str, str] = {c["name"]: c["dtype"] for c in schema_cols}
    col_order: List[str] = [c["name"] for c in schema_cols]

    for step in steps:
        stype = step.get("type", "")
        cols = [c for c in (step.get("columns") or []) if c in col_types]
        if not cols:
            continue

        if stype == "drop_columns":
            drop_set = set(cols)
            col_order = [c for c in col_order if c not in drop_set]
            for c in drop_set:
                col_types.pop(c, None)
            for r in work_rows:
                for c in drop_set:
                    r.pop(c, None)

        elif stype == "impute_median":
            for c in cols:
                vals = [v for r in work_rows if (v := _to_float(r.get(c))) is not None]
                fill = round(statistics.median(vals), 4) if vals else 0.0
                for r in work_rows:
                    if _to_float(r.get(c)) is None:
                        r[c] = fill

        elif stype == "impute_mean":
            for c in cols:
                vals = [v for r in work_rows if (v := _to_float(r.get(c))) is not None]
                fill = round(statistics.mean(vals), 4) if vals else 0.0
                for r in work_rows:
                    if _to_float(r.get(c)) is None:
                        r[c] = fill

        elif stype == "impute_most_frequent":
            for c in cols:
                vals = [r.get(c) for r in work_rows if r.get(c) is not None and r.get(c) != ""]
                fill = Counter(vals).most_common(1)[0][0] if vals else ""
                for r in work_rows:
                    if r.get(c) is None or r.get(c) == "":
                        r[c] = fill

        elif stype == "standard_scale":
            for c in cols:
                vals = [v for r in work_rows if (v := _to_float(r.get(c))) is not None]
                if len(vals) >= 2:
                    mu = statistics.mean(vals)
                    sd = statistics.pstdev(vals)
                    for r in work_rows:
                        v = _to_float(r.get(c))
                        if v is not None:
                            r[c] = round((v - mu) / sd, 4) if sd > 0 else 0.0
                col_types[c] = "float"

        elif stype == "minmax_scale":
            for c in cols:
                vals = [v for r in work_rows if (v := _to_float(r.get(c))) is not None]
                if vals:
                    lo, hi = min(vals), max(vals)
                    span = hi - lo
                    for r in work_rows:
                        v = _to_float(r.get(c))
                        if v is not None:
                            r[c] = round((v - lo) / span, 4) if span > 0 else 0.0
                col_types[c] = "float"

        elif stype == "ordinal":
            for c in cols:
                cats = sorted({str(r.get(c)) for r in work_rows if r.get(c) is not None and r.get(c) != ""})
                mapping = {cat: idx for idx, cat in enumerate(cats)}
                for r in work_rows:
                    val = r.get(c)
                    r[c] = mapping.get(str(val), -1) if val is not None and val != "" else None
                col_types[c] = "int"

        elif stype == "onehot":
            for c in cols:
                if c not in col_order:
                    continue
                cats = list(dict.fromkeys(
                    str(r.get(c)) for r in work_rows if r.get(c) is not None and r.get(c) != ""
                ))[:12]
                idx = col_order.index(c)
                new_cols = [f"{c}_{cat}" for cat in cats]
                for r in work_rows:
                    val = r.pop(c, None)
                    sval = str(val) if val is not None and val != "" else None
                    for cat, nc in zip(cats, new_cols):
                        r[nc] = 1 if sval == cat else 0
                col_types.pop(c, None)
                for nc in new_cols:
                    col_types[nc] = "int"
                col_order = col_order[:idx] + new_cols + col_order[idx + 1:]

    cols_meta = [{"name": c, "dtype": col_types.get(c, "string")} for c in col_order]
    return cols_meta, sample_before, work_rows[:limit]


def _kb_tables_exist(db: Session) -> bool:
    row = db.execute(
        text(
            "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name = 'algorithms')"
        )
    ).scalar()
    return bool(row)


def kb_summary(db: Session) -> Dict[str, Any]:
    if not _kb_tables_exist(db):
        return {
            "documents": 0,
            "algorithms": 0,
            "test_cases": 0,
            "algorithm_categories": [],
            "document_categories": [],
        }
    docs_count = db.execute(text("SELECT COUNT(*) FROM documents")).scalar() or 0
    algos_count = db.execute(text("SELECT COUNT(*) FROM algorithms")).scalar() or 0
    tests_count = db.execute(text("SELECT COUNT(*) FROM test_cases")).scalar() or 0
    algo_cats = [
        {"category": r[0], "count": r[1]}
        for r in db.execute(
            text("SELECT category, COUNT(*) FROM algorithms GROUP BY category ORDER BY category")
        ).all()
    ]
    doc_cats = [
        {"category": r[0], "count": r[1]}
        for r in db.execute(
            text("SELECT category, COUNT(*) FROM documents GROUP BY category ORDER BY category")
        ).all()
    ]
    return {
        "documents": docs_count,
        "algorithms": algos_count,
        "test_cases": tests_count,
        "algorithm_categories": algo_cats,
        "document_categories": doc_cats,
    }


def kb_list_documents(
    db: Session, category: Optional[str] = None, q: Optional[str] = None
) -> List[Dict[str, Any]]:
    if not _kb_tables_exist(db):
        return []
    clauses = []
    params: Dict[str, Any] = {}
    if category:
        clauses.append("category = :category")
        params["category"] = category
    if q:
        clauses.append("(title ILIKE :q OR content ILIKE :q OR source_file ILIKE :q)")
        params["q"] = f"%{q}%"
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = db.execute(
        text(
            f"SELECT id, title, category, source_file, content, created_at "
            f"FROM documents {where} ORDER BY id"
        ),
        params,
    ).mappings().all()
    return [
        {
            "id": r["id"],
            "title": r["title"],
            "category": r["category"],
            "source_file": r["source_file"],
            "content": r["content"],
            "created_at": r["created_at"].isoformat() if r["created_at"] else None,
        }
        for r in rows
    ]


def _filter_builtin_algos(
    category: Optional[str] = None,
    status: Optional[str] = None,
    q: Optional[str] = None,
) -> List[Dict[str, Any]]:
    out = []
    q_low = (q or "").strip().lower()
    for a in BUILTIN_KB_ALGORITHMS:
        if category and a["category"] != category:
            continue
        if status and a["implementation_status"] != status:
            continue
        if q_low:
            hay = f"{a['name']} {a['description']} {a['formula']} {a['assumptions']} {a['limitations']}".lower()
            if q_low not in hay:
                continue
        out.append(dict(a))
    return out


def kb_list_algorithms(
    db: Session,
    category: Optional[str] = None,
    status: Optional[str] = None,
    q: Optional[str] = None,
) -> List[Dict[str, Any]]:
    builtin = _filter_builtin_algos(category=category, status=status, q=q)
    if not _kb_tables_exist(db):
        return builtin
    clauses = []
    params: Dict[str, Any] = {}
    if category:
        clauses.append("a.category = :category")
        params["category"] = category
    if status:
        clauses.append("a.implementation_status = :status")
        params["status"] = status
    if q:
        clauses.append(
            "(a.name ILIKE :q OR a.description ILIKE :q OR a.formula ILIKE :q "
            "OR a.search_vector @@ plainto_tsquery('french', :q_raw))"
        )
        params["q"] = f"%{q}%"
        params["q_raw"] = q
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = db.execute(
        text(
            f"SELECT a.id, a.name, a.category, a.description, a.formula, a.assumptions, "
            f"a.limitations, a.implementation_status, a.python_module, a.python_function, "
            f"a.reference_source_file, a.reference_document_id, "
            f"COUNT(t.id) AS test_case_count "
            f"FROM algorithms a LEFT JOIN test_cases t ON t.algorithm_id = a.id "
            f"{where} GROUP BY a.id ORDER BY a.id"
        ),
        params,
    ).mappings().all()
    db_algos = [dict(r) for r in rows]
    existing_names = {r["name"].lower() for r in db_algos}
    for b in builtin:
        if b["name"].lower() not in existing_names:
            db_algos.append(b)
    return db_algos


def kb_get_algorithm(db: Session, algo_id: int) -> Optional[Dict[str, Any]]:
    for b in BUILTIN_KB_ALGORITHMS:
        if b["id"] == algo_id:
            return {**b, "test_cases": [], "document": None}
    if not _kb_tables_exist(db):
        return None
    row = db.execute(
        text(
            "SELECT id, name, category, description, formula, assumptions, limitations, "
            "implementation_status, python_module, python_function, "
            "reference_source_file, reference_document_id "
            "FROM algorithms WHERE id = :id"
        ),
        {"id": algo_id},
    ).mappings().first()
    if not row:
        return None
    algo = dict(row)
    tests = db.execute(
        text(
            "SELECT id, algorithm_id, test_name, test_category, input_data, expected_result, "
            "tolerance_absolute, tolerance_relative, reference_source, difficulty, enabled "
            "FROM test_cases WHERE algorithm_id = :id ORDER BY id"
        ),
        {"id": algo_id},
    ).mappings().all()
    algo["test_cases"] = [dict(t) for t in tests]
    if algo.get("reference_document_id"):
        doc = db.execute(
            text("SELECT id, title, category, source_file, content FROM documents WHERE id = :doc_id"),
            {"doc_id": algo["reference_document_id"]},
        ).mappings().first()
        algo["document"] = dict(doc) if doc else None
    else:
        algo["document"] = None
    return algo


def kb_list_test_cases(
    db: Session,
    algorithm_id: Optional[int] = None,
    test_category: Optional[str] = None,
    difficulty: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if not _kb_tables_exist(db):
        return []
    clauses = []
    params: Dict[str, Any] = {}
    if algorithm_id is not None:
        clauses.append("t.algorithm_id = :algorithm_id")
        params["algorithm_id"] = algorithm_id
    if test_category:
        clauses.append("t.test_category = :test_category")
        params["test_category"] = test_category
    if difficulty:
        clauses.append("t.difficulty = :difficulty")
        params["difficulty"] = difficulty
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = db.execute(
        text(
            f"SELECT t.id, t.algorithm_id, a.name AS algorithm_name, a.category AS algorithm_category, "
            f"t.test_name, t.test_category, t.input_data, t.expected_result, "
            f"t.tolerance_absolute, t.tolerance_relative, t.reference_source, t.difficulty, t.enabled "
            f"FROM test_cases t JOIN algorithms a ON a.id = t.algorithm_id "
            f"{where} ORDER BY t.id"
        ),
        params,
    ).mappings().all()
    return [dict(r) for r in rows]
