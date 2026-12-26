"""Unified literature service combining OpenAlex, arXiv, live DOI verification, fulltext, and claim grounding."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import httpx

from labclaw.config import LiteratureConfig, WorkspacePaths
from labclaw.db.repository import Repository
from labclaw.errors import NetworkInterruptedError
from labclaw.literature.arxiv import ArxivClient
from labclaw.literature.citation_guard import (
    audit_text_citations,
    export_literature_digest,
    export_verified_bibtex,
    verify_evidence_snippet,
)
from labclaw.literature.fulltext import FullTextReader, FullTextResult
from labclaw.literature.models import (
    VERIFIED_STATUSES,
    PaperCandidate,
    build_bibtex,
    make_paper_id,
    normalize_arxiv_id,
    normalize_doi,
    title_similarity,
)
from labclaw.literature.openalex import OpenAlexClient
from labclaw.literature.verifier import PaperVerifier


def deduplicate_candidates(candidates: list[PaperCandidate]) -> list[PaperCandidate]:
    """Merge duplicate papers across OpenAlex and arXiv by DOI, arXiv ID, or high title similarity."""
    merged: list[PaperCandidate] = []
    for cand in candidates:
        cand_doi = normalize_doi(cand.doi)
        cand_ax = normalize_arxiv_id(cand.arxiv_id, strip_version=True)
        matched_idx: int | None = None
        for idx, existing in enumerate(merged):
            ex_doi = normalize_doi(existing.doi)
            ex_ax = normalize_arxiv_id(existing.arxiv_id, strip_version=True)
            if cand_doi and ex_doi and cand_doi == ex_doi:
                matched_idx = idx
                break
            if cand_ax and ex_ax and cand_ax == ex_ax:
                matched_idx = idx
                break
            if title_similarity(cand.title, existing.title) >= 0.88:
                matched_idx = idx
                break

        if matched_idx is None:
            merged.append(cand.model_copy())
        else:
            ex = merged[matched_idx]
            ex.doi = ex.doi or cand.doi
            ex.arxiv_id = ex.arxiv_id or cand.arxiv_id
            ex.openalex_id = ex.openalex_id or cand.openalex_id
            ex.abstract = ex.abstract if (ex.abstract and len(ex.abstract) >= len(cand.abstract or "")) else (cand.abstract or ex.abstract)
            ex.pdf_url = ex.pdf_url or cand.pdf_url
            ex.html_url = ex.html_url or cand.html_url
            ex.venue = ex.venue or cand.venue
            ex.year = ex.year or cand.year
            ex.citation_count = ex.citation_count if ex.citation_count is not None else cand.citation_count
            if not ex.authors and cand.authors:
                ex.authors = cand.authors
            if ex.source != cand.source:
                ex.source = "both"
    return merged


class LiteratureService:
    """High-level façade used by CLI (`labclaw lit`) and agent tools."""

    def __init__(
        self,
        *,
        repo: Repository,
        paths: WorkspacePaths,
        config: LiteratureConfig,
        openalex_transport: httpx.BaseTransport | None = None,
        arxiv_transport: httpx.BaseTransport | None = None,
        crossref_transport: httpx.BaseTransport | None = None,
        fulltext_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.repo = repo
        self.paths = paths
        self.config = config
        self.openalex = OpenAlexClient(
            mailto=config.openalex_mailto,
            api_key_env=config.openalex_api_key_env,
            retry_delay=0.0 if openalex_transport is not None else 1.5,
            transport=openalex_transport,
        )
        self.arxiv = ArxivClient(
            retry_delay=0.0 if arxiv_transport is not None else 3.0,
            transport=arxiv_transport,
        )
        self.verifier = PaperVerifier(
            openalex=self.openalex,
            arxiv=self.arxiv,
            mailto=config.openalex_mailto,
            crossref_transport=crossref_transport,
        )
        self.fulltext = FullTextReader(
            workspace_root=paths.root,
            pdfs_dir=paths.pdfs_dir,
            max_chars=config.max_fulltext_chars,
            transport=fulltext_transport,
        )

    def search_and_verify(
        self,
        query: str,
        *,
        limit_per_source: int = 8,
        verify_limit: int = 10,
        on_progress: Callable[[str], None] | None = None,
    ) -> list[dict]:
        """Search OpenAlex + arXiv concurrently, batch-verify arXiv IDs & DOIs, and persist to SQLite."""

        def _notify(msg: str) -> None:
            if on_progress is not None:
                on_progress(msg)

        _notify("Searching OpenAlex & arXiv concurrently...")
        oa_results: list[PaperCandidate] = []
        ax_results: list[PaperCandidate] = []
        errors: list[str] = []

        def _fetch_oa() -> list[PaperCandidate]:
            return self.openalex.search(query, limit=limit_per_source)

        def _fetch_ax() -> list[PaperCandidate]:
            return self.arxiv.search(query, limit=limit_per_source)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_oa = pool.submit(_fetch_oa)
            f_ax = pool.submit(_fetch_ax)
            try:
                oa_results = f_oa.result()
                _notify(f"OpenAlex returned {len(oa_results)} candidates.")
            except NetworkInterruptedError as exc:
                errors.append(f"OpenAlex: {exc}")
                _notify(f"OpenAlex unavailable ({exc}); continuing with arXiv.")
            try:
                ax_results = f_ax.result()
                _notify(f"arXiv returned {len(ax_results)} candidates.")
            except NetworkInterruptedError as exc:
                errors.append(f"arXiv: {exc}")
                _notify(f"arXiv unavailable ({exc}); continuing with OpenAlex.")

        if not oa_results and not ax_results and len(errors) == 2:
            raise NetworkInterruptedError("; ".join(errors))

        raw_results = [*oa_results, *ax_results]
        deduped = deduplicate_candidates(raw_results)[:verify_limit]
        if not deduped:
            return []

        # Seed arXiv verification map with records already fetched live from arXiv API,
        # and batch-fetch only any remaining OpenAlex-discovered arXiv IDs in one polite call.
        arxiv_prefetched: dict[str, PaperCandidate] = {}
        for item in ax_results:
            if item.arxiv_id:
                base = normalize_arxiv_id(item.arxiv_id, strip_version=True) or item.arxiv_id
                arxiv_prefetched[base.lower()] = item
                arxiv_prefetched[item.arxiv_id.lower()] = item

        missing_arxiv_ids = [
            c.arxiv_id
            for c in deduped
            if c.arxiv_id
            and (normalize_arxiv_id(c.arxiv_id, strip_version=True) or c.arxiv_id).lower()
            not in arxiv_prefetched
        ]
        if missing_arxiv_ids:
            _notify(f"Batch-verifying {len(missing_arxiv_ids)} additional arXiv IDs...")
            with contextlib.suppress(NetworkInterruptedError):
                arxiv_prefetched.update(self.arxiv.lookup_by_ids(missing_arxiv_ids))

        _notify(f"Verifying {len(deduped)} candidates against Crossref / OpenAlex / arXiv...")
        with ThreadPoolExecutor(max_workers=4) as pool:
            verifications = list(
                pool.map(
                    lambda c: self.verifier.verify(c, arxiv_prefetched=arxiv_prefetched),
                    deduped,
                )
            )

        saved_papers: list[dict] = []
        used_keys: set[str] = set()

        for cand, ver in zip(deduped, verifications, strict=True):
            base_key = make_paper_id(cand.authors, cand.year, cand.title)
            key = base_key
            suffix = 2
            while key in used_keys:
                key = f"{base_key}_{suffix}"
                suffix += 1
            used_keys.add(key)

            record = {
                "paper_id": key,
                "title": cand.title,
                "authors": cand.authors,
                "year": cand.year,
                "venue": cand.venue,
                "abstract": cand.abstract,
                "doi": ver.canonical_doi or normalize_doi(cand.doi),
                "arxiv_id": ver.canonical_arxiv_id or normalize_arxiv_id(cand.arxiv_id),
                "openalex_id": cand.openalex_id,
                "pdf_url": cand.pdf_url,
                "html_url": cand.html_url,
                "citation_count": cand.citation_count,
                "source": cand.source,
                "verification_status": ver.status,
                "verification_source": ver.source,
                "verification_detail": ver.detail,
            }
            if ver.status in VERIFIED_STATUSES:
                record["bibtex"] = build_bibtex(record)
            saved = self.repo.upsert_paper(record)
            saved_papers.append(saved)

        export_verified_bibtex(self.repo, self.paths.bibtex_path)
        export_literature_digest(self.repo, self.paths.digest_path)
        return saved_papers

    def read_fulltext(self, paper_id: str) -> FullTextResult | None:
        """Fetch arXiv HTML (preferred) or PDF full text for a verified paper and update SQLite."""
        paper = self.repo.get_paper(paper_id)
        if paper is None:
            return None
        result = self.fulltext.fetch(paper)
        if result is None:
            return None
        self.repo.update_paper_fulltext(
            paper_id,
            extracted_text_path=result.extracted_text_path,
            full_text_source=result.source,
            local_pdf_path=result.local_pdf_path,
            html_url=result.html_url,
        )
        export_literature_digest(self.repo, self.paths.digest_path)
        return result

    def record_grounded_claim(
        self,
        *,
        paper_id: str,
        claim_text: str,
        evidence_snippet: str,
        section: str | None = None,
        run_id: str | None = None,
    ) -> dict:
        """Verify evidence_snippet against cached paper text and persist to `citation_claims`."""
        paper = self.repo.get_paper(paper_id)
        if paper is None:
            return {
                "ok": False,
                "error": f"Paper '{paper_id}' not found in SQLite library.",
            }
        if paper["verification_status"] not in VERIFIED_STATUSES:
            return {
                "ok": False,
                "error": f"Paper '{paper_id}' is not verified ({paper['verification_status']}); cannot ground claims.",
            }

        verified, tier, detail = verify_evidence_snippet(paper, evidence_snippet, self.paths.root)
        claim = self.repo.add_citation_claim(
            paper_id=paper_id,
            run_id=run_id,
            claim_text=claim_text,
            evidence_snippet=evidence_snippet,
            section=section,
            source_tier=tier,
            snippet_verified=verified,
        )
        if not verified:
            self.repo.add_failure(
                run_id=run_id,
                category="citation_error",
                summary=f"Ungrounded claim for [{paper_id}]: {claim_text[:100]}",
                root_cause=detail,
                lesson_learned="Fetch full text (arXiv HTML/PDF) and quote exact verbatim snippets before citing numbers.",
            )
        else:
            export_literature_digest(self.repo, self.paths.digest_path)

        return {
            "ok": verified,
            "claim_id": claim["claim_id"],
            "snippet_verified": verified,
            "source_tier": tier,
            "detail": detail,
        }

    def audit_text(self, text: str) -> dict:
        res = audit_text_citations(self.repo, text)
        return res.model_dump()

    def close(self) -> None:
        self.openalex.close()
        self.arxiv.close()
        self.verifier.close()
        self.fulltext.close()
