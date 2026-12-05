"""SQLite database management and FTS5 search for E1 validation knowledge base."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "e1_test_knowledge.db"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def has_fts5(conn: sqlite3.Connection) -> bool:
    """Check whether SQLite FTS5 is compiled and available."""
    try:
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS __fts5_probe USING fts5(x)")
        conn.execute("DROP TABLE IF EXISTS __fts5_probe")
        return True
    except sqlite3.OperationalError:
        return False


class DatabaseManager:
    """Manages SQLite connections, schema initialization, CRUD, and FTS5 search."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._fts5_enabled = False
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Context manager yielding a configured SQLite connection."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create core tables, indexes, and FTS5 virtual tables if available."""
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    source_file TEXT NOT NULL UNIQUE,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS algorithms (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    formula TEXT NOT NULL,
                    assumptions TEXT NOT NULL DEFAULT '',
                    limitations TEXT NOT NULL DEFAULT '',
                    implementation_status TEXT NOT NULL CHECK(
                        implementation_status IN ('IMPLEMENTED', 'THEORETICAL_REFERENCE', 'EXTENSION')
                    ),
                    python_module TEXT,
                    python_function TEXT,
                    reference_document_id INTEGER REFERENCES documents(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS test_cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    algorithm_id INTEGER NOT NULL REFERENCES algorithms(id) ON DELETE CASCADE,
                    test_name TEXT NOT NULL,
                    test_category TEXT NOT NULL,
                    input_data TEXT NOT NULL,
                    expected_result TEXT NOT NULL,
                    tolerance_absolute REAL NOT NULL DEFAULT 1e-9,
                    tolerance_relative REAL NOT NULL DEFAULT 1e-6,
                    reference_source TEXT NOT NULL DEFAULT '',
                    difficulty TEXT NOT NULL DEFAULT 'normal',
                    enabled INTEGER NOT NULL DEFAULT 1 CHECK(enabled IN (0, 1)),
                    UNIQUE(algorithm_id, test_name)
                );

                CREATE TABLE IF NOT EXISTS test_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    total_tests INTEGER NOT NULL DEFAULT 0,
                    passed_tests INTEGER NOT NULL DEFAULT 0,
                    failed_tests INTEGER NOT NULL DEFAULT 0,
                    error_tests INTEGER NOT NULL DEFAULT 0,
                    skipped_tests INTEGER NOT NULL DEFAULT 0,
                    execution_status TEXT NOT NULL DEFAULT 'RUNNING' CHECK(
                        execution_status IN ('RUNNING', 'COMPLETED', 'FAILED')
                    )
                );

                CREATE TABLE IF NOT EXISTS test_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    test_run_id INTEGER NOT NULL REFERENCES test_runs(id) ON DELETE CASCADE,
                    test_case_id INTEGER NOT NULL REFERENCES test_cases(id) ON DELETE CASCADE,
                    actual_result TEXT,
                    expected_result TEXT,
                    absolute_error REAL,
                    relative_error REAL,
                    status TEXT NOT NULL CHECK(
                        status IN ('PASS', 'FAIL', 'ERROR', 'SKIPPED', 'NOT IMPLEMENTED')
                    ),
                    error_message TEXT,
                    execution_time_ms REAL
                );

                CREATE INDEX IF NOT EXISTS idx_algorithms_category ON algorithms(category);
                CREATE INDEX IF NOT EXISTS idx_algorithms_status ON algorithms(implementation_status);
                CREATE INDEX IF NOT EXISTS idx_test_cases_algo ON test_cases(algorithm_id);
                CREATE INDEX IF NOT EXISTS idx_test_results_run ON test_results(test_run_id);
                CREATE INDEX IF NOT EXISTS idx_test_results_case ON test_results(test_case_id);

                CREATE TABLE IF NOT EXISTS dataset_validations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_name TEXT NOT NULL,
                    n_rows INTEGER NOT NULL,
                    n_columns INTEGER NOT NULL,
                    detected_task TEXT NOT NULL,
                    quality_score REAL,
                    passed_checks INTEGER NOT NULL,
                    total_checks INTEGER NOT NULL,
                    handoff_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._fts5_enabled = has_fts5(conn)
            if self._fts5_enabled:
                conn.executescript(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
                        title, category, source_file, content,
                        content='documents', content_rowid='id'
                    );

                    CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
                        INSERT INTO documents_fts(rowid, title, category, source_file, content)
                        VALUES (new.id, new.title, new.category, new.source_file, new.content);
                    END;
                    CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
                        INSERT INTO documents_fts(documents_fts, rowid, title, category, source_file, content)
                        VALUES ('delete', old.id, old.title, old.category, old.source_file, old.content);
                    END;
                    CREATE TRIGGER IF NOT EXISTS documents_au AFTER UPDATE ON documents BEGIN
                        INSERT INTO documents_fts(documents_fts, rowid, title, category, source_file, content)
                        VALUES ('delete', old.id, old.title, old.category, old.source_file, old.content);
                        INSERT INTO documents_fts(rowid, title, category, source_file, content)
                        VALUES (new.id, new.title, new.category, new.source_file, new.content);
                    END;

                    CREATE VIRTUAL TABLE IF NOT EXISTS algorithms_fts USING fts5(
                        name, category, description, formula, assumptions, limitations,
                        content='algorithms', content_rowid='id'
                    );

                    CREATE TRIGGER IF NOT EXISTS algorithms_ai AFTER INSERT ON algorithms BEGIN
                        INSERT INTO algorithms_fts(rowid, name, category, description, formula, assumptions, limitations)
                        VALUES (new.id, new.name, new.category, new.description, new.formula, new.assumptions, new.limitations);
                    END;
                    CREATE TRIGGER IF NOT EXISTS algorithms_ad AFTER DELETE ON algorithms BEGIN
                        INSERT INTO algorithms_fts(algorithms_fts, rowid, name, category, description, formula, assumptions, limitations)
                        VALUES ('delete', old.id, old.name, old.category, old.description, old.formula, old.assumptions, old.limitations);
                    END;
                    CREATE TRIGGER IF NOT EXISTS algorithms_au AFTER UPDATE ON algorithms BEGIN
                        INSERT INTO algorithms_fts(algorithms_fts, rowid, name, category, description, formula, assumptions, limitations)
                        VALUES ('delete', old.id, old.name, old.category, old.description, old.formula, old.assumptions, old.limitations);
                        INSERT INTO algorithms_fts(rowid, name, category, description, formula, assumptions, limitations)
                        VALUES (new.id, new.name, new.category, new.description, new.formula, new.assumptions, new.limitations);
                    END;
                    """
                )

    @property
    def fts5_enabled(self) -> bool:
        return self._fts5_enabled

    # ------------------------------------------------------------------
    # Documents CRUD
    # ------------------------------------------------------------------
    def upsert_document(
        self, title: str, category: str, source_file: str, content: str, created_at: str | None = None
    ) -> int:
        ts = created_at or utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (title, category, source_file, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(source_file) DO UPDATE SET
                    title = excluded.title,
                    category = excluded.category,
                    content = excluded.content
                """,
                (title, category, source_file, content, ts),
            )
            row = conn.execute("SELECT id FROM documents WHERE source_file = ?", (source_file,)).fetchone()
            return int(row["id"])

    def get_documents(self, category: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if category and category != "Toutes":
                rows = conn.execute(
                    "SELECT * FROM documents WHERE category = ? ORDER BY source_file", (category,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM documents ORDER BY category, source_file").fetchall()
            return [dict(r) for r in rows]

    def get_document_by_id(self, doc_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return dict(row) if row else None

    def get_document_by_source(self, source_file: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE source_file = ?", (source_file,)).fetchone()
            return dict(row) if row else None

    # ------------------------------------------------------------------
    # Algorithms CRUD
    # ------------------------------------------------------------------
    def upsert_algorithm(
        self,
        name: str,
        category: str,
        description: str,
        formula: str,
        assumptions: str = "",
        limitations: str = "",
        implementation_status: str = "IMPLEMENTED",
        python_module: str | None = None,
        python_function: str | None = None,
        reference_document_id: int | None = None,
    ) -> int:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO algorithms (
                    name, category, description, formula, assumptions, limitations,
                    implementation_status, python_module, python_function, reference_document_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    category = excluded.category,
                    description = excluded.description,
                    formula = excluded.formula,
                    assumptions = excluded.assumptions,
                    limitations = excluded.limitations,
                    implementation_status = excluded.implementation_status,
                    python_module = excluded.python_module,
                    python_function = excluded.python_function,
                    reference_document_id = COALESCE(excluded.reference_document_id, algorithms.reference_document_id)
                """,
                (
                    name,
                    category,
                    description,
                    formula,
                    assumptions,
                    limitations,
                    implementation_status,
                    python_module,
                    python_function,
                    reference_document_id,
                ),
            )
            row = conn.execute("SELECT id FROM algorithms WHERE name = ?", (name,)).fetchone()
            return int(row["id"])

    def get_algorithms(
        self, category: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        query = """
            SELECT a.*, d.title AS reference_title, d.source_file AS reference_source_file
            FROM algorithms a
            LEFT JOIN documents d ON a.reference_document_id = d.id
            WHERE 1=1
        """
        params: list[Any] = []
        if category and category != "Toutes":
            query += " AND a.category = ?"
            params.append(category)
        if status and status != "Tous":
            query += " AND a.implementation_status = ?"
            params.append(status)
        query += " ORDER BY a.category, a.name"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def get_algorithm_by_name(self, name: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT a.*, d.title AS reference_title, d.source_file AS reference_source_file
                FROM algorithms a
                LEFT JOIN documents d ON a.reference_document_id = d.id
                WHERE a.name = ?
                """,
                (name,),
            ).fetchone()
            return dict(row) if row else None

    def get_algorithm_by_id(self, algo_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM algorithms WHERE id = ?", (algo_id,)).fetchone()
            return dict(row) if row else None

    # ------------------------------------------------------------------
    # Test Cases CRUD
    # ------------------------------------------------------------------
    def upsert_test_case(
        self,
        algorithm_id: int,
        test_name: str,
        test_category: str,
        input_data: Any,
        expected_result: Any,
        tolerance_absolute: float = 1e-9,
        tolerance_relative: float = 1e-6,
        reference_source: str = "",
        difficulty: str = "normal",
        enabled: bool = True,
    ) -> int:
        input_json = input_data if isinstance(input_data, str) else json.dumps(input_data, ensure_ascii=False)
        expected_json = (
            expected_result if isinstance(expected_result, str) else json.dumps(expected_result, ensure_ascii=False)
        )
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO test_cases (
                    algorithm_id, test_name, test_category, input_data, expected_result,
                    tolerance_absolute, tolerance_relative, reference_source, difficulty, enabled
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(algorithm_id, test_name) DO UPDATE SET
                    test_category = excluded.test_category,
                    input_data = excluded.input_data,
                    expected_result = excluded.expected_result,
                    tolerance_absolute = excluded.tolerance_absolute,
                    tolerance_relative = excluded.tolerance_relative,
                    reference_source = excluded.reference_source,
                    difficulty = excluded.difficulty,
                    enabled = excluded.enabled
                """,
                (
                    algorithm_id,
                    test_name,
                    test_category,
                    input_json,
                    expected_json,
                    float(tolerance_absolute),
                    float(tolerance_relative),
                    reference_source,
                    difficulty,
                    1 if enabled else 0,
                ),
            )
            row = conn.execute(
                "SELECT id FROM test_cases WHERE algorithm_id = ? AND test_name = ?",
                (algorithm_id, test_name),
            ).fetchone()
            return int(row["id"])

    def get_test_cases(
        self,
        algorithm_id: int | None = None,
        category: str | None = None,
        only_enabled: bool = False,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT tc.*, a.name AS algorithm_name, a.category AS algorithm_category,
                   a.implementation_status, a.python_module, a.python_function
            FROM test_cases tc
            JOIN algorithms a ON tc.algorithm_id = a.id
            WHERE 1=1
        """
        params: list[Any] = []
        if algorithm_id is not None:
            query += " AND tc.algorithm_id = ?"
            params.append(algorithm_id)
        if category and category != "Toutes":
            query += " AND a.category = ?"
            params.append(category)
        if only_enabled:
            query += " AND tc.enabled = 1"
        query += " ORDER BY a.category, a.name, tc.id"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    # ------------------------------------------------------------------
    # Test Runs & Results
    # ------------------------------------------------------------------
    def create_test_run(self) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO test_runs (started_at, execution_status) VALUES (?, 'RUNNING')",
                (utc_now_iso(),),
            )
            return int(cur.lastrowid)

    def complete_test_run(
        self,
        run_id: int,
        total_tests: int,
        passed_tests: int,
        failed_tests: int,
        error_tests: int,
        skipped_tests: int,
        execution_status: str = "COMPLETED",
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE test_runs
                SET completed_at = ?,
                    total_tests = ?,
                    passed_tests = ?,
                    failed_tests = ?,
                    error_tests = ?,
                    skipped_tests = ?,
                    execution_status = ?
                WHERE id = ?
                """,
                (
                    utc_now_iso(),
                    total_tests,
                    passed_tests,
                    failed_tests,
                    error_tests,
                    skipped_tests,
                    execution_status,
                    run_id,
                ),
            )

    def insert_test_result(
        self,
        test_run_id: int,
        test_case_id: int,
        actual_result: Any,
        expected_result: Any,
        absolute_error: float | None,
        relative_error: float | None,
        status: str,
        error_message: str | None,
        execution_time_ms: float,
    ) -> int:
        actual_str = (
            actual_result if isinstance(actual_result, str) or actual_result is None
            else json.dumps(actual_result, ensure_ascii=False, default=str)
        )
        expected_str = (
            expected_result if isinstance(expected_result, str) or expected_result is None
            else json.dumps(expected_result, ensure_ascii=False, default=str)
        )
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO test_results (
                    test_run_id, test_case_id, actual_result, expected_result,
                    absolute_error, relative_error, status, error_message, execution_time_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    test_run_id,
                    test_case_id,
                    actual_str,
                    expected_str,
                    absolute_error,
                    relative_error,
                    status,
                    error_message,
                    execution_time_ms,
                ),
            )
            return int(cur.lastrowid)

    def get_test_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM test_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_latest_test_run(self) -> dict[str, Any] | None:
        runs = self.get_test_runs(limit=1)
        return runs[0] if runs else None

    def get_test_results(
        self,
        test_run_id: int | None = None,
        algorithm_name: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT tr.*, tc.test_name, tc.test_category, tc.difficulty,
                   tc.tolerance_absolute, tc.tolerance_relative, tc.reference_source,
                   a.name AS algorithm_name, a.category AS algorithm_category,
                   a.implementation_status, a.formula
            FROM test_results tr
            JOIN test_cases tc ON tr.test_case_id = tc.id
            JOIN algorithms a ON tc.algorithm_id = a.id
            WHERE 1=1
        """
        params: list[Any] = []
        if test_run_id is not None:
            query += " AND tr.test_run_id = ?"
            params.append(test_run_id)
        if algorithm_name and algorithm_name != "Tous":
            query += " AND a.name = ?"
            params.append(algorithm_name)
        if status and status != "Tous":
            query += " AND tr.status = ?"
            params.append(status)
        query += " ORDER BY tr.id ASC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    # ------------------------------------------------------------------
    # Full-text search (FTS5 with LIKE fallback)
    # ------------------------------------------------------------------
    def search_documents(self, query: str, limit: int = 25) -> list[dict[str, Any]]:
        q = query.strip()
        if not q:
            return self.get_documents()[:limit]
        with self.connect() as conn:
            if self._fts5_enabled:
                safe_q = '"' + q.replace('"', '""') + '"'
                try:
                    rows = conn.execute(
                        """
                        SELECT d.*, bm25(documents_fts) AS rank
                        FROM documents_fts
                        JOIN documents d ON documents_fts.rowid = d.id
                        WHERE documents_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (safe_q, limit),
                    ).fetchall()
                    return [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    pass
            like_q = f"%{q}%"
            rows = conn.execute(
                """
                SELECT * FROM documents
                WHERE title LIKE ? OR content LIKE ? OR source_file LIKE ?
                ORDER BY title
                LIMIT ?
                """,
                (like_q, like_q, like_q, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def search_algorithms(self, query: str, limit: int = 50) -> list[dict[str, Any]]:
        q = query.strip()
        if not q:
            return self.get_algorithms()[:limit]
        with self.connect() as conn:
            if self._fts5_enabled:
                safe_q = '"' + q.replace('"', '""') + '"'
                try:
                    rows = conn.execute(
                        """
                        SELECT a.*, bm25(algorithms_fts) AS rank
                        FROM algorithms_fts
                        JOIN algorithms a ON algorithms_fts.rowid = a.id
                        WHERE algorithms_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (safe_q, limit),
                    ).fetchall()
                    return [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    pass
            like_q = f"%{q}%"
            rows = conn.execute(
                """
                SELECT * FROM algorithms
                WHERE name LIKE ? OR description LIKE ? OR formula LIKE ? OR category LIKE ?
                ORDER BY category, name
                LIMIT ?
                """,
                (like_q, like_q, like_q, like_q, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Dashboard summary statistics
    # ------------------------------------------------------------------
    def get_dashboard_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            algo_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN implementation_status = 'IMPLEMENTED' THEN 1 ELSE 0 END) AS implemented,
                    SUM(CASE WHEN implementation_status = 'THEORETICAL_REFERENCE' THEN 1 ELSE 0 END) AS theoretical,
                    SUM(CASE WHEN implementation_status = 'EXTENSION' THEN 1 ELSE 0 END) AS extension
                FROM algorithms
                """
            ).fetchone()
            doc_count = conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()["cnt"]
            case_count = conn.execute("SELECT COUNT(*) AS cnt FROM test_cases WHERE enabled = 1").fetchone()["cnt"]
            latest_run = self.get_latest_test_run()

        pass_rate = 0.0
        if latest_run and latest_run["total_tests"] > 0:
            executed = latest_run["passed_tests"] + latest_run["failed_tests"] + latest_run["error_tests"]
            if executed > 0:
                pass_rate = 100.0 * latest_run["passed_tests"] / executed

        return {
            "total_algorithms": int(algo_counts["total"] or 0),
            "implemented_algorithms": int(algo_counts["implemented"] or 0),
            "theoretical_algorithms": int(algo_counts["theoretical"] or 0),
            "extension_algorithms": int(algo_counts["extension"] or 0),
            "total_documents": int(doc_count or 0),
            "total_test_cases": int(case_count or 0),
            "latest_run": latest_run,
            "pass_rate_pct": round(pass_rate, 2),
        }

    # ------------------------------------------------------------------
    # Dataset Validations (E1 -> E2 Handoff history)
    # ------------------------------------------------------------------
    def save_dataset_validation(
        self,
        dataset_name: str,
        n_rows: int,
        n_columns: int,
        detected_task: str,
        quality_score: float | None,
        passed_checks: int,
        total_checks: int,
        handoff_payload: dict[str, Any],
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO dataset_validations (
                    dataset_name, n_rows, n_columns, detected_task, quality_score,
                    passed_checks, total_checks, handoff_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_name,
                    int(n_rows),
                    int(n_columns),
                    detected_task,
                    float(quality_score) if quality_score is not None else None,
                    int(passed_checks),
                    int(total_checks),
                    json.dumps(handoff_payload, ensure_ascii=False, default=str),
                    utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_dataset_validations(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM dataset_validations ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
