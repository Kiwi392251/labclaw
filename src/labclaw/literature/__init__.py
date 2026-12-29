"""Free literature retrieval (OpenAlex/arXiv), HTML/PDF reading, and two-layer citation guard."""

from labclaw.literature.arxiv import ArxivClient
from labclaw.literature.citation_guard import (
    audit_text_citations,
    export_literature_digest,
    export_verified_bibtex,
    parse_bibtex_entries,
    verify_evidence_snippet,
    verify_external_file,
)
from labclaw.literature.crossref import CrossrefSearchClient
from labclaw.literature.fulltext import FullTextReader, parse_arxiv_html_to_markdown
from labclaw.literature.models import (
    CiteStyle,
    PaperCandidate,
    VerificationResult,
    format_citation,
)
from labclaw.literature.openalex import OpenAlexClient
from labclaw.literature.service import LiteratureService
from labclaw.literature.verifier import PaperVerifier

__all__ = [
    "ArxivClient",
    "CiteStyle",
    "CrossrefSearchClient",
    "FullTextReader",
    "LiteratureService",
    "OpenAlexClient",
    "PaperCandidate",
    "PaperVerifier",
    "VerificationResult",
    "audit_text_citations",
    "export_literature_digest",
    "export_verified_bibtex",
    "format_citation",
    "parse_arxiv_html_to_markdown",
    "parse_bibtex_entries",
    "verify_evidence_snippet",
    "verify_external_file",
]
