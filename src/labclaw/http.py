"""Proxy-resilient httpx.Client factory preventing crashes on malformed or SOCKS proxy env vars."""

from __future__ import annotations

import os
import re
import sys
from typing import Any

import httpx

_WARNED_KEYS: set[str] = set()
_HOST_PORT_RE = re.compile(r"^[A-Za-z0-9.\-\[\]:]+:\d{2,5}/?$")
_HTTP_SCHEME_RE = re.compile(r"^https?://\S+", re.IGNORECASE)
_PROXY_ENV_KEYS = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED_KEYS:
        return
    _WARNED_KEYS.add(key)
    print(f"[labclaw] warning: {message}", file=sys.stderr)


def _normalize_http_proxy(raw: str | None) -> str | None:
    """Return a valid http:// or https:// proxy URL if possible, normalizing scheme-less host:port."""
    if not raw:
        return None
    val = raw.strip()
    if not val:
        return None
    if _HTTP_SCHEME_RE.match(val):
        try:
            parsed = httpx.URL(val)
            if parsed.host:
                return str(parsed)
        except Exception:
            return None
        return None
    if "://" not in val and _HOST_PORT_RE.match(val):
        candidate = f"http://{val}"
        try:
            parsed = httpx.URL(candidate)
            if parsed.host:
                return str(parsed)
        except Exception:
            return None
    return None


def _pick_salvaged_http_proxy() -> str | None:
    """Look for any valid/normalizable HTTP(S) proxy in environment variables."""
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        normalized = _normalize_http_proxy(os.environ.get(key))
        if normalized:
            return normalized
    return None


def create_http_client(**kwargs: Any) -> httpx.Client:
    """Create an httpx.Client that never crashes with an unhandled traceback on broken proxy env vars.

    - Valid standard proxies work normally.
    - Scheme-less host:port proxies (e.g. `HTTP_PROXY=127.0.0.1:7890`) are auto-normalized to `http://...`.
    - Unsupported SOCKS proxies without `socksio` (e.g. `ALL_PROXY=socks5://...`) fall back to an
      available HTTP proxy (typical Clash/V2Ray setup) or direct connection with a concise warning.
    """
    try:
        return httpx.Client(**kwargs)
    except (ValueError, ImportError, httpx.InvalidURL) as exc:
        env_snapshot = {k: os.environ.get(k) for k in _PROXY_ENV_KEYS if os.environ.get(k)}
        salvaged = _pick_salvaged_http_proxy()
        fallback_kwargs = {k: v for k, v in kwargs.items() if k not in {"proxy", "proxies", "trust_env"}}
        if salvaged and fallback_kwargs.get("transport") is None:
            try:
                client = httpx.Client(proxy=salvaged, trust_env=False, **fallback_kwargs)
                _warn_once(
                    f"salvaged:{salvaged}",
                    f"Proxy env var issue ({exc}); using normalized HTTP proxy '{salvaged}'.",
                )
                return client
            except (ValueError, ImportError, httpx.InvalidURL):
                pass

        _warn_once(
            f"direct:{sorted(env_snapshot.items())}",
            (
                f"Ignoring invalid/unsupported proxy env var ({exc}); falling back to direct connection. "
                "Tip: if using Clash/V2Ray, set HTTP_PROXY=http://127.0.0.1:<port>."
            ),
        )
        return httpx.Client(trust_env=False, **fallback_kwargs)
