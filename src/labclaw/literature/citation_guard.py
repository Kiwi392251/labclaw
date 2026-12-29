"""Two-layer Citation & Evidence Guard (DOI identity + verbatim evidence_snippet grounding)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from labclaw.db.repository import Repository
from labclaw.literature.models import (
    VERIFIED_STATUSES,
    CitationAuditResult,
    PaperCandidate,
    build_bibtex,
    normalize_arxiv_id,
    normalize_doi,
)
from labclaw.literature.verifier import PaperVerifier

_CITE_KEY_RE = re.compile(r"\[@([A-Za-z0-9_.-]+)\]")
_RAW_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\],;)\"'<>]+)", re.IGNORECASE)
_RAW_ARXIV_RE = re.compile(
    r"(?:\barXiv:|https?://arxiv\.org/(?:abs|pdf|html)/)(\d{4}\.\d{4,5}(?:v\d+)?)\b",
    re.IGNORECASE,
)
_BIB_ENTRY_HEAD_RE = re.compile(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,")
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


def _extract_bib_fields(body: str) -> dict[str, str]:
    """Parse `key = {value}` or `key = \"value\"` pairs with nested brace support."""
    fields: dict[str, str] = {}
    idx = 0
    n = len(body)
    while idx < n:
        while idx < n and body[idx] in " \t\r\n,":
            idx += 1
        if idx >= n:
            break
        k_start = idx
        while idx < n and (body[idx].isalnum() or body[idx] in "_-"):
            idx += 1
        key = body[k_start:idx].strip().lower()
        while idx < n and body[idx] in " \t\r\n":
            idx += 1
        if not key or idx >= n or body[idx] != "=":
            while idx < n and body[idx] not in ",\n":
                idx += 1
            continue
        idx += 1  # skip '='
        while idx < n and body[idx] in " \t\r\n":
            idx += 1
        if idx >= n:
            break
        if body[idx] == "{":
            depth = 1
            idx += 1
            v_start = idx
            while idx < n and depth > 0:
                if body[idx] == "{":
                    depth += 1
                elif body[idx] == "}":
                    depth -= 1
                idx += 1
            val = body[v_start : max(v_start, idx - 1)]
        elif body[idx] == '"':
            idx += 1
            v_start = idx
            while idx < n and body[idx] != '"':
                if body[idx] == "\\" and idx + 1 < n:
                    idx += 2
                else:
                    idx += 1
            val = body[v_start:idx]
            if idx < n and body[idx] == '"':
                idx += 1
        else:
            v_start = idx
            while idx < n and body[idx] not in ",\r\n}":
                idx += 1
            val = body[v_start:idx]
        cleaned = re.sub(r"\s+", " ", val.replace("{", "").replace("}", "")).strip()
        if cleaned:
            fields[key] = cleaned
    return fields


def parse_bibtex_entries(text: str) -> list[dict[str, Any]]:
    """Parse BibTeX entries into normalized dicts without external parser dependencies."""
    entries: list[dict[str, Any]] = []
    n = len(text)
    pos = 0
    while pos < n:
        m = _BIB_ENTRY_HEAD_RE.search(text, pos)
        if not m:
            break
        entry_type = m.group(1).lower()
        cite_key = m.group(2).strip()
        if entry_type in {"comment", "preamble", "string"}:
            pos = m.end()
            continue
        brace_open = text.find("{", m.start())
        depth = 1
        i = brace_open + 1
        while i < n and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[m.end() : max(m.end(), i - 1)]
        pos = i
        fields = _extract_bib_fields(body)
        authors_raw = fields.get("author", "")
        authors = [a.strip() for a in re.split(r"\s+and\s+", authors_raw) if a.strip()]
        year_m = re.search(r"\b(19|20)\d{2}\b", fields.get("year", ""))
        year = int(year_m.group(0)) if year_m else None
        arxiv_raw = fields.get("eprint") or fields.get("arxiv") or ""
        if not arxiv_raw and "arxiv.org" in fields.get("url", "").lower():
            arxiv_raw = fields["url"]
        entries.append(
            {
                "paper_id": cite_key,
                "entry_type": entry_type,
                "title": fields.get("title", ""),
                "authors": authors,
                "year": year,
                "venue": fields.get("journal") or fields.get("booktitle") or fields.get("publisher"),
                "doi": normalize_doi(fields.get("doi")),
                "arxiv_id": normalize_arxiv_id(arxiv_raw),
                "abstract": fields.get("abstract"),
            }
        )
    return entries


_NON_TITLE_LABELS = {
    "doi",
    "arxiv",
    "link",
    "url",
    "paper",
    "pdf",
    "html",
    "source",
    "here",
    "ref",
    "reference",
    "references",
    "citation",
    "preprint",
    "full text",
}
_PROSE_LEAD_RE = re.compile(
    r"^(?:see|check|refer\s+to|available\s+at|read|source|link|url|doi|arxiv|ref|note|"
    r"参考|参见|见|链接|来源|原文)\b[:：\s-]*",
    re.IGNORECASE,
)


def _looks_like_claimed_title(raw: str) -> bool:
    s = re.sub(r"\s+", " ", raw).strip(" \t\r\n.,;:()[]{}<>\"'“”‘’—–-")
    if not s:
        return False
    low = s.lower()
    if low in _NON_TITLE_LABELS or low.startswith(("http://", "https://", "10.", "arxiv:")):
        return False
    if _PROSE_LEAD_RE.match(s):
        return False
    cjk_n = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    latin_words = re.findall(r"[A-Za-z][A-Za-z0-9\-']*", s)
    if cjk_n >= 4:
        return True
    return len(latin_words) >= 2 and len(s) >= 8


def _clean_title_candidate(raw: str) -> str:
    cleaned = re.sub(r"\[@[A-Za-z0-9_.-]+\]", "", raw)
    cleaned = re.sub(r"\\(?:emph|textit|textbf|title)\{([^}]*)\}", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n.,;:()[]{}<>\"'“”‘’*`—–-")
    return cleaned


def _extract_claimed_title_from_line(line: str, raw_ident: str) -> str:
    """Extract a claimed paper title adjacent to a DOI/arXiv ID on a Markdown/LaTeX/text line."""
    # 1) Markdown link text: [Claimed Paper Title](https://doi.org/...)
    for lm in re.finditer(r"\[([^\]]{4,220})\]\(([^)]+)\)", line):
        link_text, link_target = lm.group(1), lm.group(2)
        if raw_ident.lower() in link_target.lower():
            cand = _clean_title_candidate(link_text)
            if _looks_like_claimed_title(cand):
                return cand

    # 2) LaTeX \emph{Title} or \textit{Title}
    for tm in re.finditer(r"\\(?:emph|textit|title)\{([^{}]{6,220})\}", line):
        cand = _clean_title_candidate(tm.group(1))
        if _looks_like_claimed_title(cand):
            return cand

    # 3) Explicitly quoted titles: "Title", “Title”, 《Title》
    for qm in re.finditer(r'(?:"([^"]{6,220})"|“([^”]{6,220})”|《([^》]{4,220})》)', line):
        raw_q = next(g for g in qm.groups() if g)
        cand = _clean_title_candidate(raw_q)
        if _looks_like_claimed_title(cand):
            return cand

    # 4) Markdown bold / italic span before or near the identifier: **Title** or *Title*
    for bm in re.finditer(r"(?:\*\*([^*]{6,220})\*\*|\*([^*]{8,220})\*)", line):
        raw_b = bm.group(1) or bm.group(2) or ""
        cand = _clean_title_candidate(raw_b)
        if _looks_like_claimed_title(cand):
            return cand

    # 5) Structured citation line prefix before the DOI/arXiv token
    idx = line.lower().find(raw_ident.lower())
    prefix = line[:idx] if idx != -1 else line
    prefix = re.sub(r"(?:https?://(?:dx\.)?doi\.org/|https?://arxiv\.org/(?:abs|pdf|html)/|doi\s*[:=]|arxiv\s*[:=])\s*$", "", prefix, flags=re.IGNORECASE)
    prefix = re.sub(r"^\s*(?:[-*+•]|\d+[.)]|\[\d+\]|\\bibitem(?:\[[^\]]*\])?\{[^}]*\})\s*", "", prefix)
    prefix = re.sub(r"\[@[A-Za-z0-9_.-]+\]\s*", "", prefix).strip(" \t—–-|:,;(")
    if not prefix or _PROSE_LEAD_RE.match(prefix):
        return ""

    # 5a) GB/T 7714 style: Author. Title[J]. Journal
    gbt_m = re.search(r"(?:^|[.。])\s*([^.。]{6,200}?)\s*\[(?:J|C|M|D|R|EB/OL|Z)\]", prefix, flags=re.IGNORECASE)
    if gbt_m:
        cand = _clean_title_candidate(gbt_m.group(1))
        if _looks_like_claimed_title(cand):
            return cand

    # 5b) APA / Harvard style: Author (2024). Title. Venue.
    apa_m = re.search(r"\((?:19|20)\d{2}[a-z]?\)\s*[.。,:]\s*([^.。]{6,220})", prefix)
    if apa_m:
        cand = _clean_title_candidate(apa_m.group(1))
        if _looks_like_claimed_title(cand):
            return cand

    # 5c) Direct "Title (DOI: ...)" or "Title — arXiv:..."
    # If there are multiple period-separated segments, take the longest substantive middle/last segment
    segments = [seg.strip() for seg in re.split(r"[.。](?:\s+|$)", prefix) if seg.strip()]
    if len(segments) >= 2:
        # Skip leading author-like segment if a subsequent segment looks like a title
        for seg in segments[1:]:
            cand = _clean_title_candidate(seg)
            if _looks_like_claimed_title(cand) and len(cand.split()) >= 3:
                return cand
    cand = _clean_title_candidate(prefix)
    # Require >= 3 words (or >= 5 CJK chars) for unquoted direct prefix to avoid false positives on prose
    cjk_n = sum(1 for ch in cand if "\u4e00" <= ch <= "\u9fff")
    if _looks_like_claimed_title(cand) and (cjk_n >= 5 or len(re.findall(r"[A-Za-z][A-Za-z0-9\-']*", cand)) >= 3):
        return cand
    return ""


def _strip_bibtex_blocks(text: str) -> str:
    """Replace balanced `@type{...}` BibTeX blocks with blank lines to preserve line numbers."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _BIB_ENTRY_HEAD_RE.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos : m.start()])
        brace_open = text.find("{", m.start())
        depth = 1
        i = brace_open + 1
        while i < n and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        # Preserve newlines so line numbers stay accurate for remaining citations
        out.append("\n" * text[m.start() : i].count("\n"))
        pos = i
    return "".join(out)


def verify_external_file(
    path: Path,
    *,
    verifier: PaperVerifier,
    verify_online: bool = True,
) -> dict[str, Any]:
    """Audit EVERY citation (DOIs, arXiv IDs, BibTeX entries) in a .bib/.tex/.md/.txt file.

    Never drops duplicate-DOI occurrences across entries/lines: each occurrence is independently
    checked for title consistency while PaperVerifier caches underlying registry lookups.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    suffix = path.suffix.lower()

    candidates: list[tuple[str, int | None, PaperCandidate]] = []
    ref_counts: dict[str, int] = {}

    def _unique_ref(base_ref: str) -> str:
        cnt = ref_counts.get(base_ref, 0) + 1
        ref_counts[base_ref] = cnt
        return base_ref if cnt == 1 else f"{base_ref} (#{cnt})"

    has_bibtex = suffix == ".bib" or bool(_BIB_ENTRY_HEAD_RE.search(text))
    if has_bibtex:
        for entry in parse_bibtex_entries(text):
            candidates.append(
                (
                    _unique_ref(str(entry["paper_id"])),
                    None,
                    PaperCandidate(
                        title=str(entry.get("title") or ""),
                        authors=list(entry.get("authors") or []),
                        year=entry.get("year"),
                        venue=entry.get("venue"),
                        doi=entry.get("doi"),
                        arxiv_id=entry.get("arxiv_id"),
                    ),
                )
            )

    if suffix != ".bib":
        scan_text = _strip_bibtex_blocks(text) if has_bibtex else text
        for line_no, line in enumerate(scan_text.splitlines(), start=1):
            if not line.strip():
                continue
            # Deduplicate only within the SAME line (e.g. `[10.1038/x](https://doi.org/10.1038/x)`),
            # never across separate lines so wrong-title duplicates are always surfaced!
            line_seen: set[str] = set()
            for raw_doi in dict.fromkeys(_RAW_DOI_RE.findall(line)):
                norm = normalize_doi(raw_doi)
                if norm and f"doi:{norm}" not in line_seen:
                    line_seen.add(f"doi:{norm}")
                    claimed_title = _extract_claimed_title_from_line(line, raw_doi)
                    candidates.append(
                        (_unique_ref(f"doi:{norm}"), line_no, PaperCandidate(title=claimed_title, doi=norm))
                    )
            for raw_ax in dict.fromkeys(_RAW_ARXIV_RE.findall(line)):
                norm_ax = normalize_arxiv_id(raw_ax)
                if norm_ax and f"arxiv:{norm_ax}" not in line_seen:
                    line_seen.add(f"arxiv:{norm_ax}")
                    claimed_title = _extract_claimed_title_from_line(line, raw_ax)
                    candidates.append(
                        (_unique_ref(f"arXiv:{norm_ax}"), line_no, PaperCandidate(title=claimed_title, arxiv_id=norm_ax))
                    )

    items: list[dict[str, Any]] = []
    counts = {"verified": 0, "retracted": 0, "mismatch": 0, "unverified": 0}
    for ref_label, line_no, cand in candidates:
        if not verify_online:
            status = "local_unverified"
            counts["unverified"] += 1
            items.append(
                {
                    "ref": ref_label,
                    "line": line_no,
                    "title": cand.title,
                    "claimed_title": cand.title or None,
                    "doi": cand.doi,
                    "arxiv_id": cand.arxiv_id,
                    "status": status,
                    "matched_title": None,
                    "detail": "Offline mode: live registry verification skipped.",
                }
            )
            continue

        ver = verifier.verify(cand)
        if ver.status in VERIFIED_STATUSES:
            counts["verified"] += 1
        elif ver.status == "retracted":
            counts["retracted"] += 1
        elif ver.status == "mismatch":
            counts["mismatch"] += 1
        else:
            counts["unverified"] += 1
        items.append(
            {
                "ref": ref_label,
                "line": line_no,
                "title": cand.title or ver.matched_title or "",
                "claimed_title": cand.title or None,
                "doi": ver.canonical_doi or cand.doi,
                "arxiv_id": ver.canonical_arxiv_id or cand.arxiv_id,
                "status": ver.status,
                "source": ver.source,
                "matched_title": ver.matched_title,
                "similarity": round(ver.similarity, 3),
                "is_retracted": ver.is_retracted,
                "detail": ver.detail,
            }
        )

    ok = counts["retracted"] == 0 and counts["mismatch"] == 0 and counts["unverified"] == 0
    return {
        "file": str(path),
        "total": len(items),
        "ok": ok,
        **counts,
        "items": items,
    }
