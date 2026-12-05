"""Train this library for real in the AutoML lab.

The lab must be running (from automl_projects: docker compose up -d --build).
List the settings:  python train.py --settings
Example:            python train.py --rows 500 --set seed=1
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lab.cli import train  # noqa: E402

if __name__ == "__main__":
    train("08_agentic_automl")
