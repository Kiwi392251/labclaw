"""Live DOI & arXiv ID verifier (Layer-1 anti-hallucination: paper identity & title consistency)."""

from __future__ import annotations

import httpx

from labclaw.errors import NetworkInterruptedError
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
        self._crossref = httpx.Client(
            timeout=httpx.Timeout(connect=4.0, read=timeout, write=4.0, pool=4.0),
            headers={"User-Agent": ua},
            transport=crossref_transport,
            follow_redirects=True,
        )

    def _lookup_crossref_title(self, doi: str) -> str | None:
        try:
            resp = self._crossref.get(f"{CROSSREF_WORKS_URL}/{doi}")
        except httpx.HTTPError:
            return None
        if resp.status_code != 200:
            return None
        msg = (resp.json() or {}).get("message") or {}
        titles = msg.get("title") or []
        if isinstance(titles, list) and titles:
            return str(titles[0]).strip()
        return None

    def verify(
        self,
        candidate: PaperCandidate,
        *,
        arxiv_prefetched: dict[str, PaperCandidate] | None = None,
    ) -> VerificationResult:
        """Verify DOI first (Crossref -> OpenAlex fallback), then arXiv ID, enforcing title match."""
        doi = normalize_doi(candidate.doi)
        if doi:
            # 1) Try Crossref authoritative DOI metadata
            cr_title = self._lookup_crossref_title(doi)
            if cr_title:
                sim = title_similarity(candidate.title, cr_title)
                if sim >= TITLE_MATCH_THRESHOLD:
                    return VerificationResult(
                        status="verified_doi",
                        source="crossref",
                        canonical_doi=doi,
                        canonical_arxiv_id=normalize_arxiv_id(candidate.arxiv_id),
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

            # 2) OpenAlex DOI fallback (covers DataCite / arXiv 10.48550 DOIs)
            try:
                oa_hit = self.openalex.lookup_doi(doi)
            except NetworkInterruptedError:
                oa_hit = None
            if oa_hit and oa_hit.title:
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

            # DOI did not resolve anywhere: if no arXiv ID, mark unverified
            if not candidate.arxiv_id:
                return VerificationResult(
                    status="unverified",
                    source="crossref+openalex",
                    canonical_doi=doi,
                    detail=f"DOI '{doi}' not found in Crossref or OpenAlex.",
                )

        # 3) arXiv ID verification (uses batched prefetch map if supplied)
        arxiv_id = normalize_arxiv_id(candidate.arxiv_id)
        if arxiv_id:
            ax_hit: PaperCandidate | None = None
            if arxiv_prefetched is not None:
                base_ax = normalize_arxiv_id(arxiv_id, strip_version=True) or arxiv_id
                ax_hit = arxiv_prefetched.get(arxiv_id.lower()) or arxiv_prefetched.get(base_ax.lower())
            if ax_hit is None:
                try:
                    ax_hit = self.arxiv.lookup_by_id(arxiv_id)
                except NetworkInterruptedError:
                    ax_hit = None
            if ax_hit and ax_hit.title:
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
