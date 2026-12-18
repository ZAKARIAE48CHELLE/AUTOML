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
    return list(by_id.values())
