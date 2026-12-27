"""E3 configuration, read once from environment variables (no secrets in code)."""
import os
from dataclasses import dataclass, field
from pathlib import Path


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class LLMSettings:
    # fake | replay | ollama. "replay" wraps ollama and records/replays cassettes (see llm/replay.py).
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "ollama").lower())
    # Default: a Q4_K_M 4B model that fits an 8 GB GPU (RTX 3070) with room for an 8k context.
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "qwen3.5:4b"))
    base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"))
    temperature: float = field(default_factory=lambda: _float("LLM_TEMPERATURE", 0.0))
    num_ctx: int = field(default_factory=lambda: _int("LLM_NUM_CTX", 8192))
    max_tokens: int = field(default_factory=lambda: _int("LLM_MAX_TOKENS", 1024))
    timeout_s: float = field(default_factory=lambda: _float("LLM_TIMEOUT_S", 120.0))
    # Qwen-style "thinking" is slow on a laptop GPU and not needed for schema-constrained outputs.
    think: bool = field(default_factory=lambda: _bool("LLM_THINK", False))
    seed: int = field(default_factory=lambda: _int("LLM_SEED", 42))
    # Keep the model in VRAM between turns: a cold load takes ~80 s on a laptop GPU (gateway timeout is 60 s).
    keep_alive: str = field(default_factory=lambda: os.getenv("LLM_KEEP_ALIVE", "30m"))
    cassette_dir: Path = field(default_factory=lambda: Path(os.getenv("LLM_CASSETTE_DIR", "llm_cassettes")))
    # record: call the model and save; replay: only read cassettes (fails if missing); auto: replay if present, else record.
    replay_mode: str = field(default_factory=lambda: os.getenv("LLM_REPLAY_MODE", "auto").lower())


@dataclass(frozen=True)
class AgentLimits:
    max_steps: int = field(default_factory=lambda: _int("AGENT_MAX_STEPS", 5))          # tool calls per user turn
    max_llm_calls: int = field(default_factory=lambda: _int("AGENT_MAX_LLM_CALLS", 10))  # LLM calls per user turn
    max_tokens_turn: int = field(default_factory=lambda: _int("AGENT_MAX_TOKENS_TURN", 80000))   # 40000 cut Auto plans and comparisons off before the answer
    max_repairs: int = 2                                                                  # spec: at most two repairs


@dataclass(frozen=True)
class ServiceUrls:
    e1: str = field(default_factory=lambda: os.getenv("E1_SERVICE_URL", "").rstrip("/"))
    e2: str = field(default_factory=lambda: os.getenv("E2_SERVICE_URL", "").rstrip("/"))
    e4: str = field(default_factory=lambda: os.getenv("E4_SERVICE_URL", "").rstrip("/"))
    admin: str = field(default_factory=lambda: os.getenv("ADMIN_SERVICE_URL", "").rstrip("/"))
    timeout_s: float = field(default_factory=lambda: _float("SERVICE_TIMEOUT_S", 10.0))
