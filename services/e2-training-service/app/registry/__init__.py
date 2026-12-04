"""Model Registry package for E2 Model Training Service."""
from .service import register_model_version, update_model_alias

__all__ = ["register_model_version", "update_model_alias"]
