"""Per-token list prices used to turn an eval's token counts into dollars.

Prices are USD per 1M tokens (input, output) at the provider's standard tier, as listed on
their pricing pages when this table was last updated (December 2026). They exist so the
comparison can rank models on cost per 1K tickets, not to bill anyone: check the provider's
page before quoting a number, and override any model with SUPPLYPILOT_PRICE_IN_PER_1M /
SUPPLYPILOT_PRICE_OUT_PER_1M. Local models (Ollama) are priced at zero; the real cost there
is the GPU you run them on."""

from __future__ import annotations

import os

# Longest matching prefix wins, so "gemini-2.5-flash-lite" is found before "gemini-2.5-flash".
LIST_PRICES_PER_1M: dict[str, tuple[float, float]] = {
    # Anthropic
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
    # Google
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash": (0.10, 0.40),
    # OpenAI
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    # DeepSeek
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
}


def price_per_1m(model: str, backend: str = "") -> tuple[float, float] | None:
    """(input, output) USD per 1M tokens, or None when the model is unknown."""
    env_in, env_out = os.getenv("SUPPLYPILOT_PRICE_IN_PER_1M"), os.getenv("SUPPLYPILOT_PRICE_OUT_PER_1M")
    if env_in is not None and env_out is not None:
        return float(env_in), float(env_out)
    if backend in ("heuristic", "ollama"):
        return 0.0, 0.0
    name = model.split("/")[-1].lower()  # openrouter-style "vendor/model"
    matches = [k for k in LIST_PRICES_PER_1M if name.startswith(k)]
    if not matches:
        return None
    return LIST_PRICES_PER_1M[max(matches, key=len)]


def cost_usd(model: str, backend: str, input_tokens: int, output_tokens: int) -> float | None:
    prices = price_per_1m(model, backend)
    if prices is None:
        return None
    return (input_tokens * prices[0] + output_tokens * prices[1]) / 1_000_000
