"""Two-layer Citation & Evidence Guard (DOI identity + verbatim evidence_snippet grounding)."""

from __future__ import annotations

import re
from pathlib import Path

from labclaw.db.repository import Repository
from labclaw.literature.models import (
    VERIFIED_STATUSES,
    CitationAuditResult,
    build_bibtex,
    normalize_arxiv_id,
    normalize_doi,
)

_CITE_KEY_RE = re.compile(r"\[@([A-Za-z0-9_.-]+)\]")
_RAW_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\],;)\"']+)", re.IGNORECASE)
_RAW_ARXIV_RE = re.compile(r"\barXiv:(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?%?")
_WS_PUNCT_RE = re.compile(r"[^a-z0-9.%]+")


def _normalize_for_match(text: str) -> str:
    return _WS_PUNCT_RE.sub(" ", text.lower()).strip()


def _load_paper_source_texts(paper: dict, workspace_root: Path) -> list[tuple[str, str]]:
    """Return available locally cached texts for a paper as [(tier_label, raw_text)]."""
    sources: list[tuple[str, str]] = []
    if paper.get("abstract"):
        sources.append(("abstract", str(paper["abstract"])))
    ext_path = paper.get("extracted_text_path")
    if ext_path:
        full_file = (workspace_root / str(ext_path)).resolve()
        if full_file.is_file():
            tier = "full_html" if paper.get("full_text_source") == "html" else "full_pdf"
            sources.append((tier, full_file.read_text(encoding="utf-8")))
    return sources


def verify_evidence_snippet(
    paper: dict,
    evidence_snippet: str,
    workspace_root: Path,
) -> tuple[bool, str, str]:
    """Verify that `evidence_snippet` is genuinely grounded in the paper's cached text.

    Returns (verified, matched_tier_or_fallback, detail_message).
    Enforces BOTH normalized substring / contiguous-window match AND exact numeric preservation
    to prevent "real paper, fabricated numbers/conclusions".
    """
    snippet_norm = _normalize_for_match(evidence_snippet)
    if len(snippet_norm) < 8:
        return False, "abstract", "Evidence snippet is too short (<8 normalized chars) to verify."

    sources = _load_paper_source_texts(paper, workspace_root)
    if not sources:
        return False, "abstract", "No abstract or full text cached locally for this paper."

    snippet_nums = set(_NUM_TOKEN_RE.findall(evidence_snippet))
    snippet_words = snippet_norm.split()

    for tier, raw_text in sources:
        src_norm = _normalize_for_match(raw_text)
        # 1) Direct normalized substring match
        if snippet_norm in src_norm:
            return True, tier, f"Exact normalized match in {tier}."

        # 2) Minor OCR/LaTeX-spacing tolerance: every number in snippet MUST exist in source,
        #    and >= 90% of snippet tokens must appear inside a tight window in source.
        src_nums = set(_NUM_TOKEN_RE.findall(raw_text))
        if snippet_nums and not snippet_nums.issubset(src_nums):
            continue

        if len(snippet_words) >= 5:
            src_words = src_norm.split()
            win_len = min(len(src_words), max(len(snippet_words) + 4, int(len(snippet_words) * 1.25)))
            snippet_set = set(snippet_words)
            if len(src_words) >= len(snippet_words):
                # Fast sliding check using first/last anchor occurrences
                for i in range(0, len(src_words) - win_len + 1):
                    window = set(src_words[i : i + win_len])
                    overlap = len(snippet_set & window) / len(snippet_set)
                    if overlap >= 0.90:
                        return True, tier, f"High-confidence grounded match ({overlap:.0%}) in {tier}."

    has_fulltext = any(t != "abstract" for t, _ in sources)
    if not has_fulltext:
        return (
            False,
            "abstract",
            "Snippet not found in abstract; fetch full text (arXiv HTML/PDF) before citing this claim.",
        )
    return (
        False,
        sources[-1][0],
        "Evidence snippet does not match cached abstract or full text (possible fabricated claim/number).",
    )


def audit_text_citations(repo: Repository, text: str) -> CitationAuditResult:
    """Audit all inline [@paper_id], DOI, and arXiv ID references against SQLite Citation Ledger."""
    violations: list[str] = []
    verified_ids: list[str] = []
    annotated = text

    # 1) Check [@paper_id] keys
    for key in dict.fromkeys(_CITE_KEY_RE.findall(text)):
        paper = repo.get_paper(key)
        if paper is None:
            violations.append(f"Unknown citation key [@{key}] not found in SQLite library.")
            annotated = annotated.replace(f"[@{key}]", f"[@{key} UNVERIFIED]")
        elif paper["verification_status"] not in VERIFIED_STATUSES:
            violations.append(
                f"Paper [@{key}] has unverified status '{paper['verification_status']}'."
            )
            annotated = annotated.replace(f"[@{key}]", f"[@{key} UNVERIFIED]")
        else:
            verified_ids.append(key)

    # 2) Check raw DOIs mentioned in prose
    for raw_doi in dict.fromkeys(_RAW_DOI_RE.findall(text)):
        norm = normalize_doi(raw_doi)
        paper = repo.find_paper_by_doi(norm) if norm else None
        if paper is None or paper["verification_status"] not in VERIFIED_STATUSES:
            violations.append(f"Unverified or unrecorded DOI '{raw_doi}' in output.")
            annotated = annotated.replace(raw_doi, f"{raw_doi} [UNVERIFIED]")
        elif paper["paper_id"] not in verified_ids:
            verified_ids.append(paper["paper_id"])

    # 3) Check raw arXiv IDs mentioned in prose
    for raw_ax in dict.fromkeys(_RAW_ARXIV_RE.findall(text)):
        norm_ax = normalize_arxiv_id(raw_ax)
        paper = repo.find_paper_by_arxiv(norm_ax) if norm_ax else None
        if paper is None and norm_ax:
            paper = repo.find_paper_by_arxiv(normalize_arxiv_id(norm_ax, strip_version=True) or norm_ax)
        if paper is None or paper["verification_status"] not in VERIFIED_STATUSES:
            violations.append(f"Unverified or unrecorded arXiv:{raw_ax} in output.")
            annotated = annotated.replace(f"arXiv:{raw_ax}", f"arXiv:{raw_ax} [UNVERIFIED]")
        elif paper["paper_id"] not in verified_ids:
            verified_ids.append(paper["paper_id"])

    return CitationAuditResult(
        ok=len(violations) == 0,
        verified_paper_ids=verified_ids,
        violations=violations,
        annotated_text=annotated,
    )


def export_verified_bibtex(repo: Repository, bibtex_path: Path) -> int:
    """Write `papers/library.bib` containing strictly verified papers only."""
    papers = repo.list_papers(verified_only=True, limit=1000)
    bibtex_path.parent.mkdir(parents=True, exist_ok=True)
    entries = [p["bibtex"] or build_bibtex(p) for p in papers]
    bibtex_path.write_text("\n\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")
    return len(entries)


def export_literature_digest(repo: Repository, digest_path: Path) -> None:
    """Render human-readable `papers/digest.md` with verified citations and grounded claims."""
    papers = repo.list_papers(verified_only=True, limit=200)
    notes_by_paper: dict[str, list[dict]] = {}
    for n in repo.list_paper_notes():
        notes_by_paper.setdefault(n["paper_id"], []).append(n)
    claims_by_paper: dict[str, list[dict]] = {}
    for c in repo.list_citation_claims(verified_only=True):
        claims_by_paper.setdefault(c["paper_id"], []).append(c)

    lines = ["# Verified Literature Digest", ""]
    if not papers:
        lines.append("_No verified papers yet. Run `labclaw lit \"<query>\"` to fetch papers._")
    for p in papers:
        ident = f"DOI: `{p['doi']}`" if p.get("doi") else f"arXiv: `{p.get('arxiv_id')}`"
        authors = ", ".join((p.get("authors") or [])[:4])
        if len(p.get("authors") or []) > 4:
            authors += " et al."
        lines.append(f"## [{p['paper_id']}] {p['title']}")
        lines.append(
            f"- **Authors**: {authors or 'Unknown'} ({p.get('year') or 'n.d.'}) | "
            f"**Status**: `{p['verification_status']}` ({ident}) | "
            f"**Full Text**: `{p.get('full_text_source') or 'abstract_only'}`"
        )
        if p.get("abstract"):
            lines.append(f"- **Abstract**: {p['abstract'][:400]}")
        for note in notes_by_paper.get(p["paper_id"], []):
            lines.append(f"- **Takeaway ({note['read_tier']})**: {note['summary']}")
            for finding in note.get("key_findings") or []:
                lines.append(f"  - {finding}")
        for claim in claims_by_paper.get(p["paper_id"], []):
            sec = f" ({claim['section']})" if claim.get("section") else ""
            lines.append(f"- **Verified Claim{sec}**: {claim['claim_text']}")
            lines.append(f"  > \"{claim['evidence_snippet']}\"")
        lines.append("")

    digest_path.parent.mkdir(parents=True, exist_ok=True)
    digest_path.write_text("\n".join(lines), encoding="utf-8")
