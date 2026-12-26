"""Data models and normalization helpers for literature retrieval and citation verification."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

VERIFIED_STATUSES = {"verified_doi", "verified_arxiv"}
_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_ARXIV_PREFIX_RE = re.compile(
    r"^(?:https?://arxiv\.org/(?:abs|pdf|html)/|arxiv:\s*)", re.IGNORECASE
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


class PaperCandidate(BaseModel):
    """Normalized paper metadata collected from OpenAlex or arXiv."""

    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    abstract: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    pdf_url: str | None = None
    html_url: str | None = None
    citation_count: int | None = None
    source: Literal["openalex", "arxiv", "both"] = "openalex"


class VerificationResult(BaseModel):
    """Outcome of live Crossref / OpenAlex / arXiv identity verification."""

    status: Literal["verified_doi", "verified_arxiv", "unverified", "mismatch", "rejected"]
    source: str | None = None
    canonical_doi: str | None = None
    canonical_arxiv_id: str | None = None
    matched_title: str | None = None
    similarity: float = 0.0
    detail: str = ""


class CitationAuditResult(BaseModel):
    """Result of scanning text or structured specs for citation integrity."""

    ok: bool
    verified_paper_ids: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)
    annotated_text: str = ""


def normalize_doi(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = _DOI_PREFIX_RE.sub("", raw.strip()).strip().rstrip(".,;)")
    if not cleaned.startswith("10."):
        return None
    return cleaned.lower()


def normalize_arxiv_id(raw: str | None, *, strip_version: bool = False) -> str | None:
    if not raw:
        return None
    cleaned = _ARXIV_PREFIX_RE.sub("", raw.strip()).strip()
    cleaned = re.sub(r"\.pdf$", "", cleaned, flags=re.IGNORECASE)
    if strip_version:
        cleaned = re.sub(r"v\d+$", "", cleaned)
    return cleaned or None


def normalize_title_tokens(title: str) -> set[str]:
    tokens = [t for t in _NON_ALNUM_RE.split(title.lower()) if len(t) > 1]
    return set(tokens)


def title_similarity(title_a: str, title_b: str) -> float:
    """Compute Jaccard token similarity between two paper titles."""
    ta = normalize_title_tokens(title_a)
    tb = normalize_title_tokens(title_b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def make_paper_id(authors: list[str], year: int | None, title: str) -> str:
    """Generate a deterministic, human-readable citation key such as `vaswani2017_attention`."""
    surname = "anon"
    if authors:
        parts = re.findall(r"[A-Za-z]+", authors[0])
        if parts:
            surname = parts[-1].lower()
    yr = str(year) if year else "nd"
    stopwords = {"the", "for", "and", "with", "via", "from", "into", "using", "towards", "toward"}
    words = [w for w in re.findall(r"[a-z0-9]+", title.lower()) if len(w) > 2 and w not in stopwords]
    slug = words[0] if words else "paper"
    return f"{surname}{yr}_{slug}"


def build_bibtex(paper: dict) -> str:
    """Build a BibTeX entry for a verified paper record."""
    key = paper["paper_id"]
    authors = " and ".join(paper.get("authors") or ["Unknown"])
    title = str(paper.get("title") or "").replace("{", "\\{").replace("}", "\\}")
    year = paper.get("year") or ""
    venue = paper.get("venue") or ("arXiv preprint" if paper.get("arxiv_id") else "")
    lines = [
        f"@article{{{key},",
        f"  title = {{{title}}},",
        f"  author = {{{authors}}},",
    ]
    if year:
        lines.append(f"  year = {{{year}}},")
    if venue:
        lines.append(f"  journal = {{{venue}}},")
    if paper.get("doi"):
        lines.append(f"  doi = {{{paper['doi']}}},")
    if paper.get("arxiv_id"):
        lines.append(f"  eprint = {{{paper['arxiv_id']}}},")
        lines.append("  archivePrefix = {arXiv},")
    lines.append("}")
    return "\n".join(lines)
