"""Make a prediction with a model trained in the AutoML lab.

The lab must be running (from automl_projects: docker compose up -d --build).
Example:  python predict.py RUN_ID --input column=value
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lab.cli import predict  # noqa: E402

if __name__ == "__main__":
    predict("08_agentic_automl")
