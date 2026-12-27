"""Per-request metrics: latency, tokens, estimated cost, written as JSON lines."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from contextlib import contextmanager
from pathlib import Path

# USD per million tokens (input, output), Anthropic first-party list prices as of Dec 2026.
# Bedrock pricing differs by model and region, so set GDQA_PRICE_*_PER_MTOK for it.
# Output tokens include thinking tokens, which Claude bills as output.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-6": (4.00, 20.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def estimate_cost_usd(
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    price_in: float | None = None,
    price_out: float | None = None,
) -> float | None:
    if input_tokens is None or output_tokens is None:
        return None
    if price_in is None or price_out is None:
        if model not in PRICES_PER_MTOK:
            return None
        price_in, price_out = PRICES_PER_MTOK[model]
    return round((input_tokens * price_in + output_tokens * price_out) / 1_000_000, 6)


class Timer:
    def __init__(self) -> None:
        self.ms: dict[str, float] = {}

    @contextmanager
    def measure(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = round((time.perf_counter() - start) * 1000, 2)


def question_fingerprint(question: str) -> str:
    return hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]


class RequestLog:
    """Append-only JSONL log. One line per /ask request."""

    def __init__(self, log_dir: Path | None):
        self.path = Path(log_dir) / "requests.jsonl" if log_dir else None
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        if self.path is None:
            return
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; good enough for small eval runs."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]
