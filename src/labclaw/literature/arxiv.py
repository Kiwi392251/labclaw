"""arXiv Atom API client for free paper search and exact arXiv ID verification."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from labclaw.errors import NetworkInterruptedError
from labclaw.http import create_http_client
from labclaw.literature.models import PaperCandidate, normalize_arxiv_id, normalize_doi

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _clean_ws(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.split())


def _parse_entry(entry: ET.Element) -> PaperCandidate | None:
    title = _clean_ws(entry.findtext("atom:title", namespaces=ATOM_NS))
    if not title:
        return None
    raw_id = _clean_ws(entry.findtext("atom:id", namespaces=ATOM_NS))
    arxiv_id = normalize_arxiv_id(raw_id)
    if not arxiv_id:
        return None
    abstract = _clean_ws(entry.findtext("atom:summary", namespaces=ATOM_NS)) or None
    published = _clean_ws(entry.findtext("atom:published", namespaces=ATOM_NS))
    year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None

    authors = [
        _clean_ws(a.findtext("atom:name", namespaces=ATOM_NS))
        for a in entry.findall("atom:author", namespaces=ATOM_NS)
    ]
    authors = [a for a in authors if a]

    raw_doi = _clean_ws(entry.findtext("arxiv:doi", namespaces=ATOM_NS))
    doi = normalize_doi(raw_doi)
    journal_ref = _clean_ws(entry.findtext("arxiv:journal_ref", namespaces=ATOM_NS)) or "arXiv"

    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    for link in entry.findall("atom:link", namespaces=ATOM_NS):
        if link.attrib.get("title") == "pdf" and link.attrib.get("href"):
            pdf_url = link.attrib["href"]
            break

    base_id = normalize_arxiv_id(arxiv_id, strip_version=True) or arxiv_id
    return PaperCandidate(
        title=title,
        authors=authors,
        year=year,
        venue=journal_ref,
        abstract=abstract,
        doi=doi,
        arxiv_id=arxiv_id,
        pdf_url=pdf_url,
        html_url=f"https://arxiv.org/html/{base_id}",
        source="arxiv",
    )


class ArxivClient:
    """Free arXiv Atom API wrapper with polite retry on 429/503."""

    def __init__(
        self,
        *,
        timeout: float = 12.0,
        retry_delay: float = 3.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._retry_delay = retry_delay
        self._client = create_http_client(
            timeout=httpx.Timeout(connect=5.0, read=timeout, write=5.0, pool=5.0),
            headers={"User-Agent": "labclaw/0.1 (research-cli)"},
            transport=transport,
            follow_redirects=True,
        )

    def _get_with_retry(self, params: dict[str, Any]) -> httpx.Response:
        last_resp: httpx.Response | None = None
        for attempt in range(2):
            try:
                resp = self._client.get(ARXIV_API_URL, params=params)
            except httpx.HTTPError as exc:
                if attempt == 0 and self._retry_delay > 0:
                    time.sleep(min(self._retry_delay, 3.0))
                    continue
                raise NetworkInterruptedError(f"arXiv request failed: {exc}", cause=exc) from exc
            last_resp = resp
            if resp.status_code in _RETRYABLE_STATUS and attempt == 0:
                if self._retry_delay > 0:
                    ra = resp.headers.get("retry-after")
                    wait = float(ra) if ra and ra.isdigit() else self._retry_delay
                    time.sleep(min(wait, 5.0))
                continue
            return resp
        assert last_resp is not None
        return last_resp

    def _parse_feed(self, xml_text: str) -> list[PaperCandidate]:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return []
        out: list[PaperCandidate] = []
        for entry in root.findall("atom:entry", namespaces=ATOM_NS):
            parsed = _parse_entry(entry)
            if parsed is not None:
                out.append(parsed)
        return out

    def search(self, query: str, *, limit: int = 10) -> list[PaperCandidate]:
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max(1, min(limit, 50)),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        resp = self._get_with_retry(params)
        if resp.status_code != 200:
            raise NetworkInterruptedError(f"arXiv HTTP {resp.status_code}: {resp.text[:140]}")
        return self._parse_feed(resp.text)

    def lookup_by_id(self, arxiv_id: str) -> PaperCandidate | None:
        clean = normalize_arxiv_id(arxiv_id)
        if not clean:
            return None
        resp = self._get_with_retry({"id_list": clean})
        if resp.status_code != 200:
            raise NetworkInterruptedError(f"arXiv ID HTTP {resp.status_code}")
        items = self._parse_feed(resp.text)
        return items[0] if items else None

    def lookup_by_ids(self, arxiv_ids: list[str]) -> dict[str, PaperCandidate]:
        """Batch-verify multiple arXiv IDs in a single polite API request."""
        cleaned = [
            c
            for raw in arxiv_ids
            if (c := normalize_arxiv_id(raw, strip_version=True))
        ]
        unique_ids = list(dict.fromkeys(cleaned))
        if not unique_ids:
            return {}
        resp = self._get_with_retry({"id_list": ",".join(unique_ids)})
        if resp.status_code != 200:
            raise NetworkInterruptedError(f"arXiv batch ID HTTP {resp.status_code}")
        hits: dict[str, PaperCandidate] = {}
        for item in self._parse_feed(resp.text):
            if item.arxiv_id:
                base = normalize_arxiv_id(item.arxiv_id, strip_version=True) or item.arxiv_id
                hits[base.lower()] = item
                hits[item.arxiv_id.lower()] = item
        return hits

    def close(self) -> None:
        self._client.close()
