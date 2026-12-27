"""Runtime settings, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _env_opt_float(name: str) -> float | None:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("GDQA_DATA_DIR", "data")))
    log_dir: Path = field(default_factory=lambda: Path(os.getenv("GDQA_LOG_DIR", "logs")))
    log_questions: bool = field(default_factory=lambda: _env_bool("GDQA_LOG_QUESTIONS", False))

    # Ingestion
    max_upload_mb: float = field(default_factory=lambda: _env_float("GDQA_MAX_UPLOAD_MB", 10.0))
    chunk_size: int = field(default_factory=lambda: _env_int("GDQA_CHUNK_SIZE", 700))
    chunk_overlap: int = field(default_factory=lambda: _env_int("GDQA_CHUNK_OVERLAP", 120))

    # Retrieval and guardrails
    top_k: int = field(default_factory=lambda: _env_int("GDQA_TOP_K", 4))
    min_coverage: float = field(default_factory=lambda: _env_float("GDQA_MIN_COVERAGE", 0.3))
    min_tfidf: float = field(default_factory=lambda: _env_float("GDQA_MIN_TFIDF", 0.08))
    max_question_chars: int = field(
        default_factory=lambda: _env_int("GDQA_MAX_QUESTION_CHARS", 1000)
    )

    # Generation
    provider: str = field(default_factory=lambda: os.getenv("GDQA_PROVIDER", "auto").lower())
    claude_model: str = field(
        default_factory=lambda: os.getenv("GDQA_CLAUDE_MODEL", "claude-opus-5-6")
    )
    claude_effort: str = field(default_factory=lambda: os.getenv("GDQA_CLAUDE_EFFORT", "medium"))
    claude_fallbacks: str = field(
        default_factory=lambda: os.getenv("GDQA_CLAUDE_FALLBACKS", "default")
    )
    max_tokens: int = field(default_factory=lambda: _env_int("GDQA_MAX_TOKENS", 16000))
    bedrock_model_id: str = field(default_factory=lambda: os.getenv("GDQA_BEDROCK_MODEL_ID", ""))
    aws_region: str = field(
        default_factory=lambda: os.getenv(
            "AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "us-east-1")
        )
    )

    # Optional price override (USD per million tokens) for cost estimates.
    price_in_per_mtok: float | None = field(
        default_factory=lambda: _env_opt_float("GDQA_PRICE_IN_PER_MTOK")
    )
    price_out_per_mtok: float | None = field(
        default_factory=lambda: _env_opt_float("GDQA_PRICE_OUT_PER_MTOK")
    )

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)
