"""Unified message, tool, usage, and response types for BYOK LLM adapters."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolDef(BaseModel):
    """JSON-Schema tool definition passed to LLM providers."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class ToolCall(BaseModel):
    """Normalized tool invocation emitted by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """Normalized conversation turn persisted in SQLite `messages`."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class TokenUsage(BaseModel):
    """Exact token accounting parsed from provider responses."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMResponse(BaseModel):
    """Normalized response returned by every BYOK adapter."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str
    provider: str
    finish_reason: str = "stop"
