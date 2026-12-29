"""Pure-httpx Anthropic Messages API adapter."""

from __future__ import annotations

from typing import Any

import httpx

from labclaw.config import LLMModelConfig
from labclaw.http import create_http_client
from labclaw.llm.base import post_json_with_retry
from labclaw.llm.types import LLMResponse, Message, TokenUsage, ToolCall, ToolDef

ANTHROPIC_VERSION = "2023-06-01"


class AnthropicAdapter:
    """Lightweight Anthropic native /v1/messages protocol adapter using httpx."""

    provider = "anthropic"

    def __init__(
        self,
        config: LLMModelConfig,
        *,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        max_tokens: int = 4096,
        retry_base_delay: float = 0.5,
    ) -> None:
        self.config = config
        self.model = config.model
        self._api_key = api_key if api_key is not None else config.resolve_api_key()
        self._base_url = config.resolved_base_url()
        self._max_tokens = max_tokens
        self._retry_base_delay = retry_base_delay
        self._client = create_http_client(timeout=config.timeout_seconds, transport=transport)

    def _serialize_messages(
        self, messages: list[Message]
    ) -> tuple[str | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        out: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                continue
            if msg.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "toolu_unknown",
                    "content": msg.content,
                }
                # Anthropic requires consecutive tool_result blocks in one user turn
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
                continue
            if msg.role == "assistant" and msg.tool_calls:
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                out.append({"role": "assistant", "content": blocks})
                continue
            out.append({"role": msg.role, "content": msg.content})
        system_str = "\n\n".join(system_parts) if system_parts else None
        return system_str, out

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDef] | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        url = f"{self._base_url}/v1/messages"
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
        system_str, serialized = self._serialize_messages(messages)
        if json_mode:
            json_hint = "Respond strictly with a single valid JSON object and no extra prose."
            system_str = f"{system_str}\n\n{json_hint}" if system_str else json_hint

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "temperature": self.config.temperature,
            "messages": serialized,
        }
        if system_str:
            payload["system"] = system_str
        if tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]

        data = post_json_with_retry(
            self._client,
            url,
            headers=headers,
            payload=payload,
            provider=self.provider,
            max_retries=self.config.max_retries,
            base_delay=self._retry_base_delay,
        )

        text_parts: list[str] = []
        parsed_calls: list[ToolCall] = []
        for block in data.get("content") or []:
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text") or ""))
            elif btype == "tool_use":
                raw_input = block.get("input")
                parsed_calls.append(
                    ToolCall(
                        id=str(block.get("id") or f"toolu_{len(parsed_calls) + 1}"),
                        name=str(block.get("name") or ""),
                        arguments=raw_input if isinstance(raw_input, dict) else {},
                    )
                )

        usage_raw = data.get("usage") or {}
        cache_read = int(usage_raw.get("cache_read_input_tokens") or 0)
        input_tokens = int(usage_raw.get("input_tokens") or 0) + cache_read
        usage = TokenUsage(
            prompt_tokens=input_tokens,
            completion_tokens=int(usage_raw.get("output_tokens") or 0),
            cached_tokens=cache_read,
        )
        return LLMResponse(
            content="\n".join(text_parts).strip(),
            tool_calls=parsed_calls,
            usage=usage,
            model=str(data.get("model") or self.model),
            provider=self.provider,
            finish_reason=str(data.get("stop_reason") or "end_turn"),
        )

    def close(self) -> None:
        self._client.close()
