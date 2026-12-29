"""Unified literature service combining OpenAlex, arXiv, live DOI verification, fulltext, and claim grounding."""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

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
from labclaw.literature.crossref import CrossrefSearchClient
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

_EN_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in",
    "into", "is", "it", "of", "on", "or", "that", "the", "their", "this", "to",
    "vs", "versus", "what", "when", "with", "between", "during", "under", "over",
}

# Cross-domain generic academic terms that frequently cause false positives on arXiv
# (e.g. "efficiency", "strategy", "training" matching physics/CS papers during a sports-science query).
_GENERIC_ACADEMIC_WORDS = {
    "analysis", "approach", "based", "behavior", "behaviour", "case", "comparison",
    "control", "data", "deep", "design", "dynamic", "effect", "effects", "efficiency",
    "efficient", "empirical", "evaluation", "experimental", "fast", "framework",
    "high", "impact", "improved", "large", "learning", "long", "low", "method",
    "methods", "model", "modeling", "modelling", "models", "multi", "new", "novel",
    "optimal", "optimization", "performance", "rate", "rates", "research", "review",
    "short", "small", "strategies", "strategy", "study", "survey", "system", "systems",
    "task", "technique", "techniques", "test", "theory", "time", "training", "using",
}

# High-frequency broad AI/CS background terms that should NOT alone qualify a paper
# when more specific topic terms exist (prevents e.g. Yiddish/Arabic LLM papers matching
# "kv cache compression llm" solely via "llm"/"language").
_BROAD_DOMAIN_TERMS = {
    "ai", "algorithm", "algorithms", "attention", "benchmark", "benchmarks",
    "classification", "computational", "dataset", "datasets", "embedding", "embeddings",
    "generation", "generative", "inference", "language", "large", "llm", "llms",
    "machine", "neural", "network", "networks", "nlp", "parameter", "parameters",
    "prediction", "pretraining", "pretrained", "representation", "scaling", "sequence",
    "text", "token", "tokens", "transformer", "transformers", "vision",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]{2,}", re.IGNORECASE)


def _stem_token(tok: str) -> str:
    t = tok.lower()
    if len(t) <= 4 or not t.isascii():
        return t
    for suffix in ("ing", "tion", "ment", "ness", "ed", "es", "s"):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3:
            return t[: -len(suffix)]
    return t


def extract_query_terms(query: str) -> tuple[set[str], set[str]]:
    """Return (core_domain_terms, all_meaningful_terms) extracted from a search query."""
    raw_tokens = [m.group(0).lower() for m in _TOKEN_RE.finditer(query)]
    all_terms = {t for t in raw_tokens if len(t) >= 2 and t not in _EN_STOPWORDS}
    specific = {t for t in all_terms if t not in _GENERIC_ACADEMIC_WORDS}
    core = {t for t in specific if t not in _BROAD_DOMAIN_TERMS}
    return (core if core else specific), all_terms


def _query_bigrams(query: str) -> list[str]:
    tokens = [m.group(0).lower() for m in _TOKEN_RE.finditer(query) if len(m.group(0)) >= 2]
    filtered = [t for t in tokens if t not in _EN_STOPWORDS and t not in _GENERIC_ACADEMIC_WORDS]
    return [f"{a} {b}" for a, b in zip(filtered, filtered[1:], strict=False)]


def _text_token_stems(text: str) -> tuple[set[str], set[str], str]:
    lower = text.lower()
    raw = {m.group(0) for m in _TOKEN_RE.finditer(lower)}
    stems = {_stem_token(t) for t in raw}
    return raw, stems, lower


def _term_matches(term: str, raw_tokens: set[str], stems: set[str], lower_text: str) -> bool:
    if not term.isascii():
        return term in lower_text
    if term in raw_tokens:
        return True
    stem = _stem_token(term)
    if stem in stems:
        return True
    # Allow prefix match for compound words like "paddle" -> "paddleboarding"
    return len(stem) >= 4 and any(t.startswith(stem) for t in raw_tokens)


def score_candidate_relevance(cand: PaperCandidate, query: str) -> tuple[float, int]:
    """Score candidate relevance to `query`, returning (weighted_score, core_term_hits)."""
    core_terms, all_terms = extract_query_terms(query)
    if not all_terms:
        return 1.0, 1

    t_raw, t_stems, t_lower = _text_token_stems(cand.title or "")
    a_raw, a_stems, a_lower = _text_token_stems(cand.abstract or "")

    score = 0.0
    core_hits = 0
    for term in all_terms:
        in_title = _term_matches(term, t_raw, t_stems, t_lower)
        in_abs = _term_matches(term, a_raw, a_stems, a_lower)
        if not (in_title or in_abs):
            continue
        if term in core_terms:
            core_hits += 1
            if in_title:
                score += 3.0
            if in_abs:
                score += 1.2
        elif term in _BROAD_DOMAIN_TERMS:
            if in_title:
                score += 0.6
            if in_abs:
                score += 0.2
        else:
            if in_title:
                score += 0.5
            if in_abs:
                score += 0.15

    # Reward exact adjacent query phrase matches in title (e.g. "kv cache")
    for bg in _query_bigrams(query):
        if bg in t_lower:
            score += 2.5
        elif bg in a_lower:
            score += 0.8
    return score, core_hits


def filter_and_rank_candidates(
    candidates: list[PaperCandidate],
    query: str,
    *,
    limit: int = 10,
) -> tuple[list[PaperCandidate], int]:
    """Filter out off-topic papers using minimum core-term coverage and rank by query relevance."""
    core_terms, all_terms = extract_query_terms(query)
    if not all_terms:
        return candidates[:limit], 0

    n_core = len(core_terms)
    if n_core == 0:
        min_core_hits = 0
    elif n_core == 1:
        min_core_hits = 1
    elif n_core <= 3:
        min_core_hits = 2
    else:
        min_core_hits = max(2, math.ceil(n_core * 0.5))

    scored: list[tuple[float, int, PaperCandidate]] = []
    title_fallback: list[tuple[float, int, PaperCandidate]] = []
    dropped = 0
    for cand in candidates:
        score, core_hits = score_candidate_relevance(cand, query)
        if n_core > 0 and core_hits < min_core_hits:
            if core_hits >= 1 and score >= 3.0:
                title_fallback.append((score, int(cand.citation_count or 0), cand))
            dropped += 1
            continue
        if n_core == 0 and score <= 0.0:
            dropped += 1
            continue
        cites = int(cand.citation_count or 0)
        scored.append((score, cites, cand))

    # Only relax to strong title-hit fallback if strict coverage yielded zero results on a 3+ term query
    if not scored and n_core >= 3 and title_fallback:
        scored = title_fallback
        dropped = max(0, len(candidates) - len(scored))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:limit]], dropped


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
            if cand.is_retracted:
                ex.is_retracted = True
                ex.retraction_detail = ex.retraction_detail or cand.retraction_detail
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
        self.crossref = CrossrefSearchClient(
            mailto=config.openalex_mailto,
            retry_delay=0.0 if crossref_transport is not None else 1.0,
            transport=crossref_transport,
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
        sources: Literal["both", "openalex", "arxiv", "crossref"] = "both",
        apply_relevance_filter: bool = True,
        on_progress: Callable[[str], None] | None = None,
    ) -> list[dict]:
        """Search OpenAlex / arXiv (with automatic Crossref full-discipline fallback on OpenAlex 429/error)."""

        def _notify(msg: str) -> None:
            if on_progress is not None:
                on_progress(msg)

        use_oa = sources in {"both", "openalex"}
        use_ax = sources in {"both", "arxiv"}
        use_cr_direct = sources == "crossref"
        _notify(f"Searching {'OpenAlex & arXiv' if sources == 'both' else sources}...")
        oa_results: list[PaperCandidate] = []
        ax_results: list[PaperCandidate] = []
        cr_results: list[PaperCandidate] = []
        errors: list[str] = []
        oa_failed = False

        def _fetch_oa() -> list[PaperCandidate]:
            return self.openalex.search(query, limit=limit_per_source)

        def _fetch_ax() -> list[PaperCandidate]:
            return self.arxiv.search(query, limit=limit_per_source)

        def _fetch_cr() -> list[PaperCandidate]:
            return self.crossref.search(query, limit=limit_per_source)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_oa = pool.submit(_fetch_oa) if use_oa else None
            f_ax = pool.submit(_fetch_ax) if use_ax else None
            f_cr = pool.submit(_fetch_cr) if use_cr_direct else None
            if f_oa is not None:
                try:
                    oa_results = f_oa.result()
                    _notify(f"OpenAlex returned {len(oa_results)} candidates.")
                except NetworkInterruptedError as exc:
                    oa_failed = True
                    errors.append(f"OpenAlex: {exc}")
                    key_hint = (
                        " Tip: get a free OpenAlex key at https://openalex.org/settings/api "
                        f"and set {self.config.openalex_api_key_env} for higher limits."
                        if "429" in str(exc) and not self.openalex.api_key
                        else ""
                    )
                    _notify(
                        f"OpenAlex unavailable ({exc}); auto-falling back to Crossref full-discipline search.{key_hint}"
                    )
            if f_ax is not None:
                try:
                    ax_results = f_ax.result()
                    _notify(f"arXiv returned {len(ax_results)} candidates.")
                except NetworkInterruptedError as exc:
                    errors.append(f"arXiv: {exc}")
                    _notify(f"arXiv unavailable ({exc}); continuing with remaining source.")
            if f_cr is not None:
                try:
                    cr_results = f_cr.result()
                    _notify(f"Crossref returned {len(cr_results)} candidates.")
                except NetworkInterruptedError as exc:
                    errors.append(f"Crossref: {exc}")
                    _notify(f"Crossref unavailable ({exc}).")

        # Full-discipline Crossref fallback when OpenAlex rate-limits (429) or fails
        if use_oa and (oa_failed or not oa_results) and not use_cr_direct:
            try:
                cr_results = self.crossref.search(query, limit=limit_per_source)
                if cr_results:
                    _notify(f"Crossref fallback returned {len(cr_results)} full-discipline candidates.")
            except NetworkInterruptedError as exc:
                errors.append(f"Crossref fallback: {exc}")
                _notify(f"Crossref fallback unavailable ({exc}).")

        if not oa_results and not ax_results and not cr_results and errors:
            raise NetworkInterruptedError("; ".join(errors))

        raw_results = [*oa_results, *cr_results, *ax_results]
        deduped_all = deduplicate_candidates(raw_results)
        if apply_relevance_filter:
            deduped, dropped = filter_and_rank_candidates(deduped_all, query, limit=verify_limit)
            if dropped > 0:
                _notify(
                    f"Relevance filter dropped {dropped} off-topic candidates; "
                    f"keeping top {len(deduped)} relevant papers."
                )
        else:
            deduped = deduped_all[:verify_limit]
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
        self.crossref.close()
        self.verifier.close()
        self.fulltext.close()
