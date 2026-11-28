"""Inference package for E2 Model Training Service."""
from .engine import run_inference, get_model_from_registry

__all__ = ["run_inference", "get_model_from_registry"]
