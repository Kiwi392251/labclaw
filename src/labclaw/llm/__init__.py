"""BYOK LLM adapter factory and exports."""

from __future__ import annotations

import httpx

from labclaw.config import LLMModelConfig
from labclaw.errors import ConfigError
from labclaw.llm.anthropic import AnthropicAdapter
from labclaw.llm.base import LLMClient
from labclaw.llm.budget import BudgetGuard
from labclaw.llm.openai_compat import OpenAICompatAdapter
from labclaw.llm.pricing import calculate_cost, estimate_run_cost_range, resolve_pricing
from labclaw.llm.types import LLMResponse, Message, TokenUsage, ToolCall, ToolDef


def build_llm_client(
    config: LLMModelConfig,
    *,
    api_key: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> LLMClient:
    """Instantiate the configured lightweight BYOK protocol adapter."""
    if config.provider == "openai_compat":
        return OpenAICompatAdapter(config, api_key=api_key, transport=transport)
    if config.provider == "anthropic":
        return AnthropicAdapter(config, api_key=api_key, transport=transport)
    raise ConfigError(f"Unsupported LLM provider: {config.provider}")


__all__ = [
    "AnthropicAdapter",
    "BudgetGuard",
    "LLMClient",
    "LLMResponse",
    "Message",
    "OpenAICompatAdapter",
    "TokenUsage",
    "ToolCall",
    "ToolDef",
    "build_llm_client",
    "calculate_cost",
    "estimate_run_cost_range",
    "resolve_pricing",
]
