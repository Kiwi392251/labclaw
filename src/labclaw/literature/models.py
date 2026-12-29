"""Data models and normalization helpers for literature retrieval and citation verification."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

VERIFIED_STATUSES = {"verified_doi", "verified_arxiv"}
CiteStyle = Literal["apa7", "gbt7714", "ieee", "bibtex"]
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
    is_retracted: bool = False
    retraction_detail: str | None = None
    source: Literal["openalex", "arxiv", "crossref", "both"] = "openalex"


class VerificationResult(BaseModel):
    """Outcome of live Crossref / OpenAlex / arXiv identity verification."""

    status: Literal[
        "verified_doi",
        "verified_arxiv",
        "unverified",
        "mismatch",
        "retracted",
        "rejected",
    ]
    source: str | None = None
    canonical_doi: str | None = None
    canonical_arxiv_id: str | None = None
    matched_title: str | None = None
    similarity: float = 0.0
    is_retracted: bool = False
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
    lowered = title.lower()
    tokens = {t for t in _NON_ALNUM_RE.split(lowered) if len(t) > 1}
    # Include CJK characters/bigrams so Chinese titles compare accurately too
    cjk_chars = [ch for ch in lowered if "\u4e00" <= ch <= "\u9fff"]
    if cjk_chars:
        if len(cjk_chars) == 1:
            tokens.add(cjk_chars[0])
        else:
            for i in range(len(cjk_chars) - 1):
                tokens.add(cjk_chars[i] + cjk_chars[i + 1])
    return tokens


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


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _format_apa_author(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        return "Unknown"
    if _has_cjk(cleaned) or "," in cleaned:
        return cleaned
    parts = cleaned.split()
    if len(parts) == 1:
        return parts[0]
    surname = parts[-1]
    initials = " ".join(f"{p[0].upper()}." for p in parts[:-1] if p)
    return f"{surname}, {initials}" if initials else surname


def format_citation(paper: dict[str, Any], style: CiteStyle = "apa7") -> str:
    """Deterministically format a paper record into GB/T 7714-2015, APA 7th, IEEE, or BibTeX."""
    if style == "bibtex":
        return str(paper.get("bibtex") or build_bibtex(paper))

    authors = [str(a).strip() for a in (paper.get("authors") or []) if str(a).strip()]
    title = str(paper.get("title") or "Untitled").strip().rstrip(".")
    year = str(paper.get("year") or "n.d.")
    venue = str(paper.get("venue") or "").strip()
    raw_doi = str(paper.get("doi") or "").strip()
    doi = _DOI_PREFIX_RE.sub("", raw_doi).strip().rstrip(".,;)") if raw_doi else None
    if doi and not doi.startswith("10."):
        doi = None
    arxiv_id = normalize_arxiv_id(paper.get("arxiv_id"))

    if style == "gbt7714":
        is_zh = _has_cjk(title) or any(_has_cjk(a) for a in authors[:3])
        if not authors:
            author_str = "佚名" if is_zh else "Anonymous"
        elif len(authors) <= 3:
            author_str = ", ".join(authors)
        else:
            suffix = ", 等" if is_zh else ", et al"
            author_str = ", ".join(authors[:3]) + suffix
        doc_type = "[J]" if venue and "arxiv" not in venue.lower() else "[EB/OL]"
        venue_part = f". {venue}, {year}" if venue else f". arXiv:{arxiv_id}, {year}" if arxiv_id else f". {year}"
        ident = f". DOI:{doi}" if doi else (f". https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "")
        return f"{author_str}. {title}{doc_type}{venue_part}{ident}."

    if style == "apa7":
        if not authors:
            author_str = "Unknown."
        elif len(authors) == 1:
            author_str = f"{_format_apa_author(authors[0])}."
        elif len(authors) <= 5:
            formatted = [_format_apa_author(a) for a in authors]
            author_str = ", ".join(formatted[:-1]) + f", & {formatted[-1]}"
        else:
            author_str = f"{_format_apa_author(authors[0])}, et al."
        venue_str = f" {venue}." if venue else (f" arXiv preprint arXiv:{arxiv_id}." if arxiv_id else "")
        ident = f" https://doi.org/{doi}" if doi else (f" https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "")
        return f"{author_str} ({year}). {title}.{venue_str}{ident}".strip()

    # Compact IEEE-style academic line (default for slide footnotes)
    if not authors:
        first_author = "Unknown"
    else:
        first = authors[0]
        short = first if _has_cjk(first) else first.split()[-1]
        first_author = f"{short} et al." if len(authors) > 1 else short
    pid = paper.get("paper_id") or ""
    prefix = f"[{pid}] " if pid else ""
    ident = f"DOI: {doi}" if doi else (f"arXiv:{arxiv_id}" if arxiv_id else "local")
    return f"{prefix}{first_author} ({year}) | {ident}"
