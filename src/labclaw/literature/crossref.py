"""Free Crossref Works Search client used as an automatic full-discipline fallback when OpenAlex rate-limits."""

from __future__ import annotations

import re
import time
from typing import Any

import httpx

from labclaw.errors import NetworkInterruptedError
from labclaw.http import create_http_client
from labclaw.literature.models import PaperCandidate, normalize_doi

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_JATS_TAG_RE = re.compile(r"<[^>]+>")


def _strip_jats(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", _JATS_TAG_RE.sub(" ", raw)).strip()
    return cleaned or None


def _parse_crossref_item(item: dict[str, Any]) -> PaperCandidate | None:
    titles = item.get("title") or []
    title = str(titles[0]).strip() if isinstance(titles, list) and titles else ""
    if not title:
        return None
    doi = normalize_doi(item.get("DOI"))

    authors: list[str] = []
    for a in (item.get("author") or [])[:12]:
        if not isinstance(a, dict):
            continue
        given = str(a.get("given") or "").strip()
        family = str(a.get("family") or "").strip()
        full = f"{given} {family}".strip() or str(a.get("name") or "").strip()
        if full:
            authors.append(full)

    year: int | None = None
    for date_key in ("published-print", "published-online", "issued", "created"):
        dp = (item.get(date_key) or {}).get("date-parts") or []
        if isinstance(dp, list) and dp and isinstance(dp[0], list) and dp[0]:
            try:
                year = int(dp[0][0])
                break
            except (TypeError, ValueError):
                pass

    containers = item.get("container-title") or []
    venue = str(containers[0]).strip() if isinstance(containers, list) and containers else None
    abstract = _strip_jats(item.get("abstract"))
    cites_raw = item.get("is-referenced-by-count")
    citation_count = int(cites_raw) if isinstance(cites_raw, int) else None

    is_retracted = False
    retraction_detail: str | None = None
    for upd in item.get("update-to") or []:
        if not isinstance(upd, dict):
            continue
        utype = str(upd.get("type") or "").lower()
        ulabel = str(upd.get("label") or "").lower()
        if "retract" in utype or "retract" in ulabel or "withdraw" in utype:
            is_retracted = True
            retraction_detail = f"Crossref update-to notice: {upd.get('label') or upd.get('type')}"
            break
    if not is_retracted:
        rel = item.get("relation") or {}
        if isinstance(rel, dict) and rel.get("is-retracted-by"):
            is_retracted = True
            retraction_detail = "Crossref relation: is-retracted-by notice present."

    return PaperCandidate(
        title=title,
        authors=authors,
        year=year,
        venue=venue,
        abstract=abstract,
        doi=doi,
        citation_count=citation_count,
        is_retracted=is_retracted,
        retraction_detail=retraction_detail,
        source="crossref",
    )


class CrossrefSearchClient:
    """Zero-key Crossref Works API search client covering all academic disciplines."""

    def __init__(
        self,
        *,
        mailto: str | None = None,
        timeout: float = 10.0,
        retry_delay: float = 1.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._retry_delay = retry_delay
        ua = f"labclaw/0.3 (mailto:{mailto})" if mailto else "labclaw/0.3 (https://github.com/Kiwi392251/labclaw)"
        self._client = create_http_client(
            timeout=httpx.Timeout(connect=5.0, read=timeout, write=5.0, pool=5.0),
            headers={"User-Agent": ua},
            transport=transport,
            follow_redirects=True,
        )

    def search(self, query: str, *, limit: int = 10) -> list[PaperCandidate]:
        params: dict[str, Any] = {
            "query": query,
            "rows": max(1, min(limit, 25)),
            "select": "DOI,title,author,published-print,published-online,issued,container-title,abstract,is-referenced-by-count,update-to,relation",
        }
        last_resp: httpx.Response | None = None
        for attempt in range(2):
            try:
                resp = self._client.get(CROSSREF_WORKS_URL, params=params)
            except httpx.HTTPError as exc:
                if attempt == 0 and self._retry_delay > 0:
                    time.sleep(self._retry_delay)
                    continue
                raise NetworkInterruptedError(f"Crossref search failed: {exc}", cause=exc) from exc
            last_resp = resp
            if resp.status_code in _RETRYABLE_STATUS and attempt == 0:
                if self._retry_delay > 0:
                    time.sleep(self._retry_delay)
                continue
            break

        if last_resp is None or last_resp.status_code >= 400:
            code = last_resp.status_code if last_resp is not None else "unknown"
            raise NetworkInterruptedError(f"Crossref search returned HTTP {code}")

        items = ((last_resp.json() or {}).get("message") or {}).get("items") or []
        out: list[PaperCandidate] = []
        for raw in items:
            if isinstance(raw, dict):
                cand = _parse_crossref_item(raw)
                if cand is not None:
                    out.append(cand)
        return out

    def close(self) -> None:
        self._client.close()
