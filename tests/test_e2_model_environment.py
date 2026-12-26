"""The environment recorded with a model lists the library that trained it (scikit-learn is imported as sklearn)."""
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "services" / "e2-training-service" / "app"))

from registry.service import get_current_environment  # noqa: E402


def test_the_environment_lists_scikit_learn():
    env = get_current_environment()
    assert f"scikit-learn=={version('scikit-learn')}" in env and env[0].startswith("python==")
