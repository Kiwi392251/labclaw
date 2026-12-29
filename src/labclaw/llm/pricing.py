"""Built-in model pricing table (USD per 1M tokens) with user override support."""

from __future__ import annotations

from labclaw.config import PricingOverride
from labclaw.llm.types import Message, TokenUsage

# Built-in reference pricing in USD per 1M tokens: (input, output, cached_input)
# Users can override or add any model in `.labclaw/config.toml` -> [pricing_overrides."model"]
BUILTIN_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    # OpenAI
    "gpt-4o": (2.50, 10.00, 1.25),
    "gpt-4o-mini": (0.15, 0.60, 0.075),
    "gpt-4.1": (2.00, 8.00, 0.50),
    "gpt-4.1-mini": (0.40, 1.60, 0.10),
    "gpt-4.1-nano": (0.10, 0.40, 0.025),
    "o3-mini": (1.10, 4.40, 0.55),
    "o4-mini": (1.10, 4.40, 0.275),
    # Anthropic Claude
    "claude-sonnet-4": (3.00, 15.00, 0.30),
    "claude-3-7-sonnet": (3.00, 15.00, 0.30),
    "claude-3-5-sonnet": (3.00, 15.00, 0.30),
    "claude-3-5-haiku": (0.80, 4.00, 0.08),
    "claude-opus-4": (15.00, 75.00, 1.50),
    # DeepSeek
    "deepseek-chat": (0.27, 1.10, 0.07),
    "deepseek-reasoner": (0.55, 2.19, 0.14),
    # Google Gemini (OpenAI-compat or OpenRouter)
    "gemini-2.5-pro": (1.25, 10.00, 0.31),
    "gemini-2.5-flash": (0.15, 0.60, 0.0375),
    "gemini-2.0-flash": (0.10, 0.40, 0.025),
    # Qwen / DashScope
    "qwen-max": (1.60, 6.40, 0.40),
    "qwen-plus": (0.40, 1.20, 0.10),
    "qwen-turbo": (0.05, 0.20, 0.01),
    # Zhipu AI / BigModel GLM (USD approx from CNY list prices)
    "glm-5.3-flash": (0.11, 0.39, 0.032),
    "glm-4.7-flash": (0.05, 0.15, 0.015),
    "glm-5": (0.60, 2.40, 0.15),
    "glm-4-flash": (0.00, 0.00, 0.00),
}


def resolve_pricing(
    model: str,
    overrides: dict[str, PricingOverride] | None = None,
) -> tuple[tuple[float, float, float], str]:
    """Return ((input, output, cached_input) per 1M tokens, source_label)."""
    clean = model.strip().lower()
    # Strip provider prefixes such as "openai/gpt-4o-mini" or "anthropic/claude-sonnet-4"
    short = clean.split("/")[-1]

    if overrides:
        for key, ov in overrides.items():
            if key.strip().lower() in (clean, short):
                cached = ov.cached_input_per_1m if ov.cached_input_per_1m is not None else ov.input_per_1m
                return (ov.input_per_1m, ov.output_per_1m, cached), "user_override"

    if short in BUILTIN_PRICING_PER_1M:
        return BUILTIN_PRICING_PER_1M[short], "builtin"

    # Match dated snapshots like "gpt-4o-mini-2024-07-18" or "claude-3-5-sonnet-20241022"
    for prefix, prices in sorted(BUILTIN_PRICING_PER_1M.items(), key=lambda kv: -len(kv[0])):
        if short.startswith(prefix):
            return prices, "builtin"

    return (0.0, 0.0, 0.0), "unknown_zero"


def calculate_cost(
    model: str,
    usage: TokenUsage,
    overrides: dict[str, PricingOverride] | None = None,
) -> tuple[float, str]:
    """Compute exact USD cost from provider-reported token usage."""
    (in_rate, out_rate, cached_rate), source = resolve_pricing(model, overrides)
    cached = min(max(usage.cached_tokens, 0), max(usage.prompt_tokens, 0))
    uncached_prompt = max(usage.prompt_tokens - cached, 0)
    cost = (
        (uncached_prompt * in_rate)
        + (cached * cached_rate)
        + (max(usage.completion_tokens, 0) * out_rate)
    ) / 1_000_000.0
    return round(cost, 8), source


def estimate_min_input_cost(
    model: str,
    messages: list[Message],
    overrides: dict[str, PricingOverride] | None = None,
) -> float:
    """Conservative lower-bound USD estimate for pre-flight budget circuit breaking."""
    (in_rate, _, _), _ = resolve_pricing(model, overrides)
    if in_rate <= 0.0:
        return 0.0
    total_chars = sum(len(m.content) for m in messages)
    approx_tokens = max(total_chars // 4, 1)
    return round((approx_tokens * in_rate) / 1_000_000.0, 8)


# Typical empirical (min_in, max_in, min_out, max_out) token bands per phase for --dry-run preview
_PHASE_TOKEN_BANDS: dict[str, tuple[int, int, int, int]] = {
    "literature": (10_000, 28_000, 1_500, 4_500),
    "plan": (4_000, 12_000, 1_200, 3_000),
    "experiment": (15_000, 45_000, 3_500, 10_000),
    "analyze": (10_000, 24_000, 2_000, 5_000),
    "ppt": (6_000, 16_000, 1_800, 4_000),
}


def estimate_run_cost_range(
    phases: list[str],
    *,
    strong_model: str,
    fast_model: str,
    overrides: dict[str, PricingOverride] | None = None,
) -> dict[str, object]:
    """Estimate indicative token and USD cost bands for `labclaw run --dry-run` (zero API calls)."""
    rows: list[dict[str, object]] = []
    total_low = 0.0
    total_high = 0.0
    total_tok_low = 0
    total_tok_high = 0
    any_unknown = False

    for phase in phases:
        model = fast_model if phase == "literature" else strong_model
        (in_rate, out_rate, _), source = resolve_pricing(model, overrides)
        if source == "unknown_zero":
            any_unknown = True
        min_in, max_in, min_out, max_out = _PHASE_TOKEN_BANDS.get(phase, (8_000, 20_000, 1_500, 4_000))
        low_usd = ((min_in * in_rate) + (min_out * out_rate)) / 1_000_000.0
        high_usd = ((max_in * in_rate) + (max_out * out_rate)) / 1_000_000.0
        total_low += low_usd
        total_high += high_usd
        total_tok_low += min_in + min_out
        total_tok_high += max_in + max_out
        rows.append(
            {
                "phase": phase,
                "model": model,
                "pricing_source": source,
                "input_per_1m": in_rate,
                "output_per_1m": out_rate,
                "tokens_low": min_in + min_out,
                "tokens_high": max_in + max_out,
                "usd_low": round(low_usd, 4),
                "usd_high": round(high_usd, 4),
            }
        )

    return {
        "phases": rows,
        "tokens_low": total_tok_low,
        "tokens_high": total_tok_high,
        "usd_low": round(total_low, 4),
        "usd_high": round(total_high, 4),
        "has_unknown_pricing": any_unknown,
    }
