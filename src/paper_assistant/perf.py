"""Latency / token / cost summaries shared by the UI and the eval (pure functions, no I/O)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def percentile(values: Sequence[float], q: float) -> float | None:
    """q-th percentile (0-100) with linear interpolation; None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarise(calls: Iterable[dict]) -> dict:
    """Summarise LLM calls. Each call: latency_ms, input_tokens, output_tokens, cost_usd (or None).

    `total_cost_usd` is None unless EVERY call has a cost, so a partial sum is never presented
    as a total.
    """
    calls = list(calls)
    latencies = [float(c["latency_ms"]) for c in calls]
    costs = [c.get("cost_usd") for c in calls]
    n = len(calls)
    return {
        "n": n,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "mean_input_tokens": sum(c["input_tokens"] for c in calls) / n if n else None,
        "mean_output_tokens": sum(c["output_tokens"] for c in calls) / n if n else None,
        "total_cost_usd": sum(costs) if n and all(c is not None for c in costs) else None,
    }


def format_cost(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value == 0:
        return "$0 (local)"
    return f"${value:.4f}" if value < 0.01 else f"${value:.3f}"


def format_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f} ms"
