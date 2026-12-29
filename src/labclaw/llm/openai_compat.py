"""Pure-httpx OpenAI-compatible adapter (OpenAI, DeepSeek, OpenRouter, Gemini compat, Qwen, Ollama)."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from labclaw.config import LLMModelConfig
from labclaw.errors import LLMProviderError, NetworkInterruptedError
from labclaw.http import create_http_client
from labclaw.llm.base import RETRYABLE_STATUS_CODES, post_json_with_retry
from labclaw.llm.types import LLMResponse, Message, TokenUsage, ToolCall, ToolDef


class OpenAICompatAdapter:
    """Lightweight OpenAI Chat Completions protocol adapter using httpx."""

    provider = "openai_compat"

    def __init__(
        self,
        config: LLMModelConfig,
        *,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        retry_base_delay: float = 0.5,
    ) -> None:
        self.config = config
        self.model = config.model
        self._api_key = api_key if api_key is not None else config.resolve_api_key()
        self._base_url = config.resolved_base_url()
        self._retry_base_delay = retry_base_delay
        self._client = create_http_client(timeout=config.timeout_seconds, transport=transport)

    def _serialize_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        serialized: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                serialized.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "call_unknown",
                        "content": msg.content,
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
                serialized.append(entry)
            else:
                serialized.append({"role": msg.role, "content": msg.content})
        return serialized

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDef] | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._serialize_messages(messages),
            "temperature": self.config.temperature,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
            payload["tool_choice"] = "auto"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.config.max_tokens is not None:
            payload["max_tokens"] = self.config.max_tokens
        if self.config.extra_body:
            payload.update(self.config.extra_body)

        if self.config.stream:
            return self._complete_stream(url, headers=headers, payload=payload)

        data = post_json_with_retry(
            self._client,
            url,
            headers=headers,
            payload=payload,
            provider=self.provider,
            max_retries=self.config.max_retries,
            base_delay=self._retry_base_delay,
        )
        return self._parse_non_stream_response(data)

    def _complete_stream(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> LLMResponse:
        """Consume OpenAI-compatible SSE stream, preventing idle read timeouts on reasoning models."""
        stream_payload = {**payload, "stream": True}
        attempts = max(1, self.config.max_retries)
        last_exc: Exception | None = None

        for attempt in range(attempts):
            content_parts: list[str] = []
            tc_accum: dict[int, dict[str, str]] = {}
            usage_raw: dict[str, Any] = {}
            resp_model = self.model
            finish_reason = "stop"
            try:
                with self._client.stream("POST", url, headers=headers, json=stream_payload) as resp:
                    if resp.status_code in RETRYABLE_STATUS_CODES:
                        body_txt = resp.read().decode("utf-8", errors="replace")[:300]
                        last_exc = LLMProviderError(
                            self.provider,
                            f"HTTP {resp.status_code}: {body_txt}",
                            status_code=resp.status_code,
                        )
                        if attempt + 1 < attempts:
                            time.sleep(self._retry_base_delay * (2**attempt))
                            continue
                        raise last_exc
                    if resp.status_code >= 400:
                        body_txt = resp.read().decode("utf-8", errors="replace")[:500]
                        raise LLMProviderError(
                            self.provider,
                            f"HTTP {resp.status_code}: {body_txt}",
                            status_code=resp.status_code,
                        )

                    ctype = resp.headers.get("content-type", "").lower()
                    if "application/json" in ctype and "event-stream" not in ctype:
                        data = json.loads(resp.read().decode("utf-8"))
                        return self._parse_non_stream_response(data)

                    for line in resp.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        chunk_str = line[5:].strip()
                        if chunk_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(chunk_str)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("model"):
                            resp_model = str(chunk["model"])
                        if chunk.get("usage"):
                            usage_raw = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        c0 = choices[0]
                        if c0.get("finish_reason"):
                            finish_reason = str(c0["finish_reason"])
                        delta = c0.get("delta") or {}
                        if delta.get("content"):
                            content_parts.append(str(delta["content"]))
                        for tc_delta in delta.get("tool_calls") or []:
                            idx = int(tc_delta.get("index", 0))
                            slot = tc_accum.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if tc_delta.get("id"):
                                slot["id"] = str(tc_delta["id"])
                            fn = tc_delta.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot["arguments"] += str(fn["arguments"])
            except (
                httpx.TimeoutException,
                httpx.ConnectError,
                httpx.RemoteProtocolError,
                httpx.NetworkError,
            ) as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    time.sleep(self._retry_base_delay * (2**attempt))
                    continue
                raise NetworkInterruptedError(
                    f"Network interrupted streaming {self.provider} ({url}): {exc}",
                    cause=exc,
                ) from exc

            parsed_calls: list[ToolCall] = []
            for idx in sorted(tc_accum):
                slot = tc_accum[idx]
                raw_args = slot["arguments"]
                try:
                    args_dict = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args_dict = {"_raw": raw_args}
                parsed_calls.append(
                    ToolCall(
                        id=slot["id"] or f"call_{idx + 1}",
                        name=slot["name"],
                        arguments=args_dict if isinstance(args_dict, dict) else {},
                    )
                )

            prompt_details = usage_raw.get("prompt_tokens_details") or {}
            cached_tokens = int(
                prompt_details.get("cached_tokens")
                or usage_raw.get("prompt_cache_hit_tokens")
                or 0
            )
            usage = TokenUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
                completion_tokens=int(usage_raw.get("completion_tokens") or 0),
                cached_tokens=cached_tokens,
            )
            return LLMResponse(
                content="".join(content_parts),
                tool_calls=parsed_calls,
                usage=usage,
                model=resp_model,
                provider=self.provider,
                finish_reason=finish_reason,
            )

        raise NetworkInterruptedError(
            f"Streaming request to {self.provider} failed after {attempts} attempts",
            cause=last_exc,
        )

    def _parse_non_stream_response(self, data: dict[str, Any]) -> LLMResponse:

        choices = data.get("choices")
        if not choices or not isinstance(choices, list):
            raise LLMProviderError(self.provider, f"Missing choices in response: {data}")
        first = choices[0]
        msg_obj = first.get("message", {})
        content = msg_obj.get("content") or ""
        parsed_calls: list[ToolCall] = []
        for raw_tc in msg_obj.get("tool_calls") or []:
            fn = raw_tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args_dict = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args_dict = {"_raw": raw_args}
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                args_dict = {}
            parsed_calls.append(
                ToolCall(
                    id=str(raw_tc.get("id") or f"call_{len(parsed_calls) + 1}"),
                    name=str(fn.get("name") or ""),
                    arguments=args_dict,
                )
            )

        usage_raw = data.get("usage") or {}
        prompt_details = usage_raw.get("prompt_tokens_details") or {}
        cached_tokens = int(
            prompt_details.get("cached_tokens")
            or usage_raw.get("prompt_cache_hit_tokens")
            or 0
        )
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            cached_tokens=cached_tokens,
        )
        return LLMResponse(
            content=str(content),
            tool_calls=parsed_calls,
            usage=usage,
            model=str(data.get("model") or self.model),
            provider=self.provider,
            finish_reason=str(first.get("finish_reason") or "stop"),
        )

    def close(self) -> None:
        self._client.close()
