"""Cost estimates. Prices are NEVER hard-coded: they change, differ per model and region, and a
wrong number in a benchmark is worse than none. Set them yourself from the provider's price page:

    ANTHROPIC_INPUT_PRICE_PER_MTOK=...   ANTHROPIC_OUTPUT_PRICE_PER_MTOK=...   (USD per 1M tokens)
    BEDROCK_INPUT_PRICE_PER_MTOK=...     BEDROCK_OUTPUT_PRICE_PER_MTOK=...

Set them for the model you are actually running. Without them, cost is reported as None ("n/a").
Local inference (Ollama) costs nothing per token, so it is always 0.0.
"""

from __future__ import annotations

import os

from paper_assistant.providers.base import Usage

FREE_PROVIDERS = {"ollama"}


def _price(provider: str, direction: str) -> float | None:
    name = f"{provider.upper()}_{direction}_PRICE_PER_MTOK"
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(
            f"{name} must be a number (USD per million tokens), got {raw!r}"
        ) from error
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    return value


def cost_usd(provider: str, usage: Usage) -> float | None:
    """Estimated USD for this usage, or None when the prices are not configured."""
    if provider in FREE_PROVIDERS:
        return 0.0
    price_in, price_out = _price(provider, "INPUT"), _price(provider, "OUTPUT")
    if price_in is None or price_out is None:
        return None
    return (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000
