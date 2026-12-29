"""Live DOI & arXiv ID verifier (Layer-1 anti-hallucination: paper identity & title consistency)."""

from __future__ import annotations

import httpx

from labclaw.errors import NetworkInterruptedError
from labclaw.http import create_http_client
from labclaw.literature.arxiv import ArxivClient
from labclaw.literature.models import (
    PaperCandidate,
    VerificationResult,
    normalize_arxiv_id,
    normalize_doi,
    title_similarity,
)
from labclaw.literature.openalex import OpenAlexClient

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
TITLE_MATCH_THRESHOLD = 0.75


class PaperVerifier:
    """Verifies candidate papers against Crossref, OpenAlex, and arXiv live registries."""

    def __init__(
        self,
        *,
        openalex: OpenAlexClient,
        arxiv: ArxivClient,
        mailto: str | None = None,
        timeout: float = 8.0,
        crossref_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.openalex = openalex
        self.arxiv = arxiv
        ua = f"labclaw/0.1 (mailto:{mailto})" if mailto else "labclaw/0.1"
        self._crossref = create_http_client(
            timeout=httpx.Timeout(connect=4.0, read=timeout, write=4.0, pool=4.0),
            headers={"User-Agent": ua},
            transport=crossref_transport,
            follow_redirects=True,
        )
        # In-memory lookup caches so duplicate DOIs/arXiv IDs only hit remote registries once
        # while still evaluating title_similarity independently for every input citation!
        self._crossref_cache: dict[str, tuple[str | None, bool, str | None]] = {}
        self._openalex_cache: dict[str, PaperCandidate | None] = {}
        self._arxiv_cache: dict[str, PaperCandidate | None] = {}

    def _lookup_crossref_meta(self, doi: str) -> tuple[str | None, bool, str | None]:
        """Return (title, is_retracted, retraction_detail) from Crossref Works API."""
        if doi in self._crossref_cache:
            return self._crossref_cache[doi]
        try:
            resp = self._crossref.get(f"{CROSSREF_WORKS_URL}/{doi}")
        except httpx.HTTPError:
            return None, False, None
        if resp.status_code != 200:
            self._crossref_cache[doi] = (None, False, None)
            return None, False, None
        msg = (resp.json() or {}).get("message") or {}
        titles = msg.get("title") or []
        title = str(titles[0]).strip() if isinstance(titles, list) and titles else None

        retracted = False
        retraction_note: str | None = None
        for upd in msg.get("update-to") or []:
            if not isinstance(upd, dict):
                continue
            utype = str(upd.get("type") or "").lower()
            ulabel = str(upd.get("label") or "").lower()
            if "retract" in utype or "retract" in ulabel or "withdraw" in utype:
                retracted = True
                retraction_note = f"Crossref update-to notice: {upd.get('label') or upd.get('type')}"
                break
        if not retracted:
            rel = msg.get("relation") or {}
            if isinstance(rel, dict) and rel.get("is-retracted-by"):
                retracted = True
                retraction_note = "Crossref relation: is-retracted-by notice present."
        result = (title, retracted, retraction_note)
        self._crossref_cache[doi] = result
        return result

    def verify(
        self,
        candidate: PaperCandidate,
        *,
        arxiv_prefetched: dict[str, PaperCandidate] | None = None,
    ) -> VerificationResult:
        """Verify DOI first (Crossref -> OpenAlex fallback), then arXiv ID, enforcing title match & retraction guard."""
        doi = normalize_doi(candidate.doi)
        arxiv_id = normalize_arxiv_id(candidate.arxiv_id)
        if not arxiv_id and doi and doi.startswith("10.48550/arxiv."):
            arxiv_id = normalize_arxiv_id(doi.split("arxiv.", 1)[1])

        # 0) Immediate retraction intercept if upstream metadata already flagged retraction
        if candidate.is_retracted:
            return VerificationResult(
                status="retracted",
                source=candidate.source,
                canonical_doi=doi,
                canonical_arxiv_id=arxiv_id,
                matched_title=candidate.title,
                similarity=1.0,
                is_retracted=True,
                detail=candidate.retraction_detail or "Paper is flagged as RETRACTED by OpenAlex.",
            )

        if doi:
            # 1) Try Crossref authoritative DOI metadata
            cr_title, cr_retracted, cr_retract_note = self._lookup_crossref_meta(doi)
            if cr_retracted:
                return VerificationResult(
                    status="retracted",
                    source="crossref",
                    canonical_doi=doi,
                    canonical_arxiv_id=arxiv_id,
                    matched_title=cr_title or candidate.title,
                    similarity=title_similarity(candidate.title, cr_title) if (cr_title and candidate.title) else 1.0,
                    is_retracted=True,
                    detail=cr_retract_note or f"DOI '{doi}' is RETRACTED according to Crossref.",
                )
            if cr_title:
                if not candidate.title.strip():
                    return VerificationResult(
                        status="verified_doi",
                        source="crossref",
                        canonical_doi=doi,
                        canonical_arxiv_id=arxiv_id,
                        matched_title=cr_title,
                        similarity=1.0,
                        detail=f"Crossref DOI resolved to '{cr_title}'",
                    )
                sim = title_similarity(candidate.title, cr_title)
                if sim >= TITLE_MATCH_THRESHOLD:
                    return VerificationResult(
                        status="verified_doi",
                        source="crossref",
                        canonical_doi=doi,
                        canonical_arxiv_id=arxiv_id,
                        matched_title=cr_title,
                        similarity=sim,
                        detail=f"Crossref DOI verified (title similarity={sim:.2f})",
                    )
                return VerificationResult(
                    status="mismatch",
                    source="crossref",
                    canonical_doi=doi,
                    matched_title=cr_title,
                    similarity=sim,
                    detail=(
                        f"DOI '{doi}' resolves to a different paper '{cr_title}' "
                        f"(similarity={sim:.2f} < {TITLE_MATCH_THRESHOLD})"
                    ),
                )

            # 2) OpenAlex DOI fallback (covers DataCite / arXiv 10.48550 DOIs & retraction status)
            if doi in self._openalex_cache:
                oa_hit = self._openalex_cache[doi]
            else:
                try:
                    oa_hit = self.openalex.lookup_doi(doi)
                    self._openalex_cache[doi] = oa_hit
                except NetworkInterruptedError:
                    oa_hit = None
            if oa_hit and oa_hit.is_retracted:
                return VerificationResult(
                    status="retracted",
                    source="openalex",
                    canonical_doi=doi,
                    canonical_arxiv_id=normalize_arxiv_id(candidate.arxiv_id or oa_hit.arxiv_id),
                    matched_title=oa_hit.title,
                    similarity=title_similarity(candidate.title, oa_hit.title) if candidate.title.strip() else 1.0,
                    is_retracted=True,
                    detail=oa_hit.retraction_detail or f"DOI '{doi}' is RETRACTED according to OpenAlex.",
                )
            if oa_hit and oa_hit.title:
                if not candidate.title.strip():
                    return VerificationResult(
                        status="verified_doi",
                        source="openalex",
                        canonical_doi=doi,
                        canonical_arxiv_id=normalize_arxiv_id(candidate.arxiv_id or oa_hit.arxiv_id),
                        matched_title=oa_hit.title,
                        similarity=1.0,
                        detail=f"OpenAlex DOI resolved to '{oa_hit.title}'",
                    )
                sim = title_similarity(candidate.title, oa_hit.title)
                if sim >= TITLE_MATCH_THRESHOLD:
                    return VerificationResult(
                        status="verified_doi",
                        source="openalex",
                        canonical_doi=doi,
                        canonical_arxiv_id=normalize_arxiv_id(candidate.arxiv_id or oa_hit.arxiv_id),
                        matched_title=oa_hit.title,
                        similarity=sim,
                        detail=f"OpenAlex DOI verified (title similarity={sim:.2f})",
                    )
                return VerificationResult(
                    status="mismatch",
                    source="openalex",
                    canonical_doi=doi,
                    matched_title=oa_hit.title,
                    similarity=sim,
                    detail=(
                        f"DOI '{doi}' resolved via OpenAlex to mismatched title '{oa_hit.title}' "
                        f"(similarity={sim:.2f})"
                    ),
                )

            # DOI did not resolve anywhere: if no arXiv ID (including DataCite arXiv DOI), mark unverified
            if not arxiv_id:
                return VerificationResult(
                    status="unverified",
                    source="crossref+openalex",
                    canonical_doi=doi,
                    detail=f"DOI '{doi}' not found in Crossref or OpenAlex.",
                )

        # 3) arXiv ID verification (uses batched prefetch map if supplied)
        if arxiv_id:
            ax_hit: PaperCandidate | None = None
            if arxiv_prefetched is not None:
                base_ax = normalize_arxiv_id(arxiv_id, strip_version=True) or arxiv_id
                ax_hit = arxiv_prefetched.get(arxiv_id.lower()) or arxiv_prefetched.get(base_ax.lower())
            if ax_hit is None:
                ax_key = (normalize_arxiv_id(arxiv_id, strip_version=True) or arxiv_id).lower()
                if ax_key in self._arxiv_cache:
                    ax_hit = self._arxiv_cache[ax_key]
                else:
                    try:
                        ax_hit = self.arxiv.lookup_by_id(arxiv_id)
                        self._arxiv_cache[ax_key] = ax_hit
                    except NetworkInterruptedError:
                        ax_hit = None
            if ax_hit and ax_hit.title:
                if not candidate.title.strip():
                    return VerificationResult(
                        status="verified_arxiv",
                        source="arxiv",
                        canonical_doi=ax_hit.doi or doi,
                        canonical_arxiv_id=ax_hit.arxiv_id,
                        matched_title=ax_hit.title,
                        similarity=1.0,
                        detail=f"arXiv ID resolved to '{ax_hit.title}'",
                    )
                sim = title_similarity(candidate.title, ax_hit.title)
                if sim >= TITLE_MATCH_THRESHOLD:
                    return VerificationResult(
                        status="verified_arxiv",
                        source="arxiv",
                        canonical_doi=ax_hit.doi or doi,
                        canonical_arxiv_id=ax_hit.arxiv_id,
                        matched_title=ax_hit.title,
                        similarity=sim,
                        detail=f"arXiv ID verified (title similarity={sim:.2f})",
                    )
                return VerificationResult(
                    status="mismatch",
                    source="arxiv",
                    canonical_arxiv_id=arxiv_id,
                    matched_title=ax_hit.title,
                    similarity=sim,
                    detail=(
                        f"arXiv ID '{arxiv_id}' resolves to mismatched title '{ax_hit.title}' "
                        f"(similarity={sim:.2f})"
                    ),
                )
            return VerificationResult(
                status="unverified",
                source="arxiv",
                canonical_arxiv_id=arxiv_id,
                detail=f"arXiv ID '{arxiv_id}' not found.",
            )

        return VerificationResult(
            status="unverified",
            source=None,
            detail="Candidate lacks both a valid DOI and an arXiv ID.",
        )

    def close(self) -> None:
        self._crossref.close()
