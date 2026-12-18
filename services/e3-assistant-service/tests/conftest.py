"""E3 test setup: import this service's `app` package (other services also name theirs `app`).

Run with:  python -m pytest services/e3-assistant-service/tests
"""
import os
import sys
from pathlib import Path

import pytest

SERVICE_DIR = Path(__file__).resolve().parents[1]
ROOT = SERVICE_DIR.parents[1]


def _use_e3_app() -> None:
    for m in [m for m in sys.modules if m == "app" or m.startswith("app.")]:
        mod = sys.modules[m]
        if not str(getattr(mod, "__file__", "") or "").startswith(str(SERVICE_DIR)):
            del sys.modules[m]
    if str(SERVICE_DIR) not in sys.path:
        sys.path.insert(0, str(SERVICE_DIR))


_use_e3_app()
_DB_FILE = SERVICE_DIR / "tests" / ".e3_test.db"
_DB_FILE.unlink(missing_ok=True)   # fresh database for every test session
os.environ["DATABASE_URL"] = f"sqlite:///{_DB_FILE.as_posix()}"
os.environ.setdefault("LLM_PROVIDER", "fake")   # never reach a local Ollama from the tests
for var in ("E1_SERVICE_URL", "E2_SERVICE_URL", "E4_SERVICE_URL"):
    os.environ.pop(var, None)


@pytest.fixture(scope="session", autouse=True)
def _db():
    from app.database import init_db
    init_db()
    yield
