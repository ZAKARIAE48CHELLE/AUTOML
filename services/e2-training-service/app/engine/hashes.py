import hashlib
import json
from typing import Any, Dict


def calculate_config_hash(model_id: str, params: Dict[str, Any], seed: int = 42) -> str:
    """Calculates deterministic SHA-256 hash of model configuration."""
    raw = json.dumps({
        "model_id": model_id,
        "params": params,
        "seed": seed
    }, sort_keys=True)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"sha256:{digest[:16]}"


def calculate_protocol_hash(
    split_id: str,
    preprocess_spec_id: str,
    primary_metric: str,
    target: str = ""
) -> str:
    """Calculates deterministic SHA-256 hash of evaluation protocol.

    Two runs can only be compared fairly in a Leaderboard if their protocol_hash matches.
    """
    raw = json.dumps({
        "split_id": split_id,
        "preprocess_spec_id": preprocess_spec_id,
        "primary_metric": primary_metric,
        "target": target
    }, sort_keys=True)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"sha256:{digest[:16]}"
