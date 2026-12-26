"""Base LLMClient protocol and network-resilient HTTP retry helper."""

from __future__ import annotations

import time
from typing import Any, Protocol

import httpx

from labclaw.errors import LLMProviderError, NetworkInterruptedError
from labclaw.llm.types import LLMResponse, Message, ToolDef

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class LLMClient(Protocol):
    """Minimal protocol implemented by all BYOK LLM adapters."""

    provider: str
    model: str

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDef] | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        ...


def post_json_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    provider: str,
    max_retries: int = 3,
    base_delay: float = 0.5,
) -> dict[str, Any]:
    """POST JSON with exponential backoff; translate transport drops to NetworkInterruptedError."""
    attempts = max(1, max_retries)
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            resp = client.post(url, headers=headers, json=payload)
        except (
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
            httpx.NetworkError,
        ) as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(base_delay * (2**attempt))
                continue
            raise NetworkInterruptedError(
                f"Network interrupted calling {provider} ({url}): {exc}",
                cause=exc,
            ) from exc

        if resp.status_code in RETRYABLE_STATUS_CODES:
            last_exc = LLMProviderError(
                provider,
                f"HTTP {resp.status_code}: {resp.text[:300]}",
                status_code=resp.status_code,
            )
            if attempt + 1 < attempts:
                retry_after = resp.headers.get("retry-after")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else base_delay * (2**attempt)
                time.sleep(min(delay, 10.0))
                continue
            raise last_exc

        if resp.status_code >= 400:
            raise LLMProviderError(
                provider,
                f"HTTP {resp.status_code}: {resp.text[:500]}",
                status_code=resp.status_code,
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise LLMProviderError(provider, f"Invalid JSON response: {exc}") from exc
        if not isinstance(data, dict):
            raise LLMProviderError(provider, f"Expected JSON object response, got {type(data).__name__}")
        return data

    raise NetworkInterruptedError(f"Request to {provider} failed after {attempts} attempts", cause=last_exc)
