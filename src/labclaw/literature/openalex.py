"""OpenAlex REST API client (free, polite pool aware) for paper search and DOI lookup."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from labclaw.errors import NetworkInterruptedError
from labclaw.http import create_http_client
from labclaw.literature.models import PaperCandidate, normalize_arxiv_id, normalize_doi

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    if not inverted_index or not isinstance(inverted_index, dict):
        return None
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        for pos in idxs:
            positions.append((pos, word))
    if not positions:
        return None
    positions.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positions)


def _extract_arxiv_from_work(work: dict[str, Any]) -> str | None:
    ids = work.get("ids") or {}
    for val in ids.values():
        if isinstance(val, str) and "arxiv" in val.lower():
            return normalize_arxiv_id(val)
    primary = work.get("primary_location") or {}
    landing = str(primary.get("landing_page_url") or "")
    if "arxiv.org" in landing.lower():
        return normalize_arxiv_id(landing)
    doi = normalize_doi(work.get("doi"))
    if doi and doi.startswith("10.48550/arxiv."):
        return doi.split("10.48550/arxiv.", 1)[1]
    return None


def _parse_work(work: dict[str, Any]) -> PaperCandidate:
    authors: list[str] = []
    for authorship in work.get("authorships") or []:
        author = authorship.get("author") or {}
        name = author.get("display_name")
        if name:
            authors.append(str(name))
    primary_loc = work.get("primary_location") or {}
    source_obj = primary_loc.get("source") or {}
    venue = source_obj.get("display_name")
    oa = work.get("open_access") or {}
    pdf_url = primary_loc.get("pdf_url") or oa.get("oa_url")
    doi = normalize_doi(work.get("doi"))
    arxiv_id = _extract_arxiv_from_work(work)
    html_url = f"https://arxiv.org/html/{arxiv_id}" if arxiv_id else None
    if arxiv_id and not pdf_url:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    is_retracted = bool(work.get("is_retracted"))
    return PaperCandidate(
        title=str(work.get("display_name") or work.get("title") or "").strip(),
        authors=authors,
        year=work.get("publication_year"),
        venue=str(venue) if venue else None,
        abstract=_reconstruct_abstract(work.get("abstract_inverted_index")),
        doi=doi,
        arxiv_id=arxiv_id,
        openalex_id=str(work.get("id")) if work.get("id") else None,
        pdf_url=str(pdf_url) if pdf_url else None,
        html_url=html_url,
        citation_count=work.get("cited_by_count"),
        is_retracted=is_retracted,
        retraction_detail="Marked as retracted in OpenAlex." if is_retracted else None,
        source="openalex",
    )


class OpenAlexClient:
    """Free OpenAlex API wrapper with polite-pool User-Agent, optional API key, and 429 retry."""

    def __init__(
        self,
        *,
        mailto: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OPENALEX_API_KEY",
        timeout: float = 10.0,
        retry_delay: float = 1.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.mailto = mailto
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env)
        self._retry_delay = retry_delay
        ua = f"labclaw/0.1 (mailto:{mailto})" if mailto else "labclaw/0.1 (https://github.com/labclaw)"
        self._client = create_http_client(
            timeout=httpx.Timeout(connect=5.0, read=timeout, write=5.0, pool=5.0),
            headers={"User-Agent": ua},
            transport=transport,
            follow_redirects=True,
        )

    def _get_with_retry(self, url: str, *, params: dict[str, Any]) -> httpx.Response:
        if self.api_key and "api_key" not in params:
            params = {**params, "api_key": self.api_key}
        last_resp: httpx.Response | None = None
        for attempt in range(2):
            try:
                resp = self._client.get(url, params=params)
            except httpx.HTTPError as exc:
                if attempt == 0 and self._retry_delay > 0:
                    time.sleep(self._retry_delay)
                    continue
                raise NetworkInterruptedError(f"OpenAlex request failed: {exc}", cause=exc) from exc
            last_resp = resp
            if resp.status_code in _RETRYABLE_STATUS and attempt == 0:
                if self._retry_delay > 0:
                    time.sleep(self._retry_delay)
                continue
            return resp
        assert last_resp is not None
        return last_resp

    def search(self, query: str, *, limit: int = 10) -> list[PaperCandidate]:
        params: dict[str, Any] = {"search": query, "per-page": max(1, min(limit, 50))}
        if self.mailto:
            params["mailto"] = self.mailto
        resp = self._get_with_retry(OPENALEX_WORKS_URL, params=params)
        if resp.status_code != 200:
            detail = ""
            try:
                body = resp.json()
                detail = str(body.get("message") or body.get("error") or "")[:140]
            except Exception:
                detail = resp.text[:140]
            hint = " (tip: export OPENALEX_API_KEY for uninterrupted free access)" if resp.status_code == 429 and not self.api_key else ""
            raise NetworkInterruptedError(f"OpenAlex HTTP {resp.status_code}: {detail}{hint}")
        payload = resp.json()
        return [
            p
            for item in (payload.get("results") or [])
            if (p := _parse_work(item)).title
        ]

    def lookup_doi(self, doi: str) -> PaperCandidate | None:
        norm = normalize_doi(doi)
        if not norm:
            return None
        url = f"{OPENALEX_WORKS_URL}/https://doi.org/{norm}"
        params = {"mailto": self.mailto} if self.mailto else {}
        resp = self._get_with_retry(url, params=params)
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise NetworkInterruptedError(f"OpenAlex DOI HTTP {resp.status_code}")
        return _parse_work(resp.json())

    def close(self) -> None:
        self._client.close()
