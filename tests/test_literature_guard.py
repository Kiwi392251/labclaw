"""Phase 2 tests: OpenAlex/arXiv retrieval, HTML-first+PDF fallback, DOI & evidence_snippet anti-hallucination."""

from __future__ import annotations

import httpx

from labclaw.config import LiteratureConfig, WorkspacePaths
from labclaw.db import Repository
from labclaw.literature import (
    LiteratureService,
    audit_text_citations,
    parse_arxiv_html_to_markdown,
)

SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v1</id>
    <published>2024-01-22T00:00:00Z</published>
    <title>Sparse KV Cache Compression for Long-Context Transformers</title>
    <summary>We introduce SparseKV, achieving 4.2x memory reduction with 91.5% retention on LongBench.</summary>
    <author><name>Jane Doe</name></author>
    <author><name>John Smith</name></author>
    <link title="pdf" href="https://arxiv.org/pdf/2401.12345v1.pdf" rel="related" type="application/pdf"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2305.99999v1</id>
    <published>2023-05-10T00:00:00Z</published>
    <title>Legacy PDF-Only Benchmark Study</title>
    <summary>An older study available only as PDF.</summary>
    <author><name>Bob Lee</name></author>
  </entry>
</feed>
"""

SAMPLE_ARXIV_HTML = """<!DOCTYPE html>
<html>
<head><title>SparseKV</title><style>.hidden{display:none}</style></head>
<body>
<nav>Navigation chrome</nav>
<article>
  <h1>1 Introduction</h1>
  <p>We define the compressed attention score as
    <math display="inline">
      <semantics>
        <mrow><mi>A</mi></mrow>
        <annotation encoding="application/x-tex">\\text{Softmax}(QK^T/\\sqrt{d})</annotation>
      </semantics>
    </math>
    over retained tokens.
  </p>
  <h2>2 Results</h2>
  <table>
    <tr><th>Method</th><th>Memory</th><th>LongBench</th></tr>
    <tr><td>Full Cache</td><td>1.0x</td><td>92.1%</td></tr>
    <tr><td>SparseKV</td><td>4.2x</td><td>91.5%</td></tr>
  </table>
  <p>On RULER 128k, SparseKV attains 88.4% exact match while cutting latency by 2.7x.</p>
</article>
<footer>Footer noise</footer>
</body>
</html>
"""


def _make_minimal_pdf_bytes(text: str) -> bytes:
    """Build a valid minimal 1-page PDF containing `text` without external fonts or files."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 50 700 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        (
            f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
            + stream
            + b"\nendstream endobj\n"
        ),
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(buf)


def test_parse_arxiv_html_preserves_latex_and_markdown_table() -> None:
    md = parse_arxiv_html_to_markdown(SAMPLE_ARXIV_HTML)
    assert "# 1 Introduction" in md
    assert r"$\text{Softmax}(QK^T/\sqrt{d})$" in md
    assert "| Method | Memory | LongBench |" in md
    assert "| SparseKV | 4.2x | 91.5% |" in md
    assert "Navigation chrome" not in md
    assert "Footer noise" not in md


def test_search_verify_fulltext_fallback_and_dual_anti_hallucination(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    def openalex_handler(request: httpx.Request) -> httpx.Response:
        if "search=" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W1",
                            "display_name": "Attention Is All You Need",
                            "publication_year": 2017,
                            "doi": "https://doi.org/10.5555/3295222.3295349",
                            "cited_by_count": 100000,
                            "authorships": [{"author": {"display_name": "Ashish Vaswani"}}],
                            "abstract_inverted_index": {
                                "Transformer": [0],
                                "achieves": [1],
                                "28.4": [2],
                                "BLEU": [3],
                                "on": [4],
                                "WMT14.": [5],
                            },
                            "primary_location": {"source": {"display_name": "NeurIPS"}},
                        },
                        {
                            # Real DOI in Crossref, but mismatched title!
                            "id": "https://openalex.org/W2",
                            "display_name": "Hallucinated Quantum Gravity Solver",
                            "publication_year": 2025,
                            "doi": "https://doi.org/10.1000/wrongtitle",
                            "authorships": [{"author": {"display_name": "Eve Mallory"}}],
                        },
                        {
                            # Non-existent DOI
                            "id": "https://openalex.org/W3",
                            "display_name": "Fabricated Paper With Fake DOI",
                            "publication_year": 2025,
                            "doi": "https://doi.org/10.9999/nonexistent",
                            "authorships": [{"author": {"display_name": "Fake Author"}}],
                        },
                    ]
                },
            )
        return httpx.Response(404)

    def crossref_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.lower()
        if "10.5555/3295222.3295349" in path:
            return httpx.Response(200, json={"message": {"title": ["Attention Is All You Need"]}})
        if "10.1000/wrongtitle" in path:
            return httpx.Response(
                200, json={"message": {"title": ["Completely Unrelated Botany Survey"]}}
            )
        return httpx.Response(404)

    def arxiv_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "id_list=2401.12345" in url:
            return httpx.Response(200, text=SAMPLE_ARXIV_XML)
        if "id_list=2305.99999" in url:
            single = SAMPLE_ARXIV_XML.replace(
                "<entry>\n    <id>http://arxiv.org/abs/2401.12345v1</id>",
                "<!-- skipped -->",
            )
            # Return just the second entry cleanly
            second = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<feed xmlns="http://www.w3.org/2005/Atom">'
                "<entry><id>http://arxiv.org/abs/2305.99999v1</id>"
                "<published>2023-05-10T00:00:00Z</published>"
                "<title>Legacy PDF-Only Benchmark Study</title>"
                "<summary>An older study available only as PDF.</summary>"
                "<author><name>Bob Lee</name></author></entry></feed>"
            )
            _ = single
            return httpx.Response(200, text=second)
        return httpx.Response(200, text=SAMPLE_ARXIV_XML)

    pdf_bytes = _make_minimal_pdf_bytes("Legacy benchmark reports 77.3 percent baseline accuracy.")

    def fulltext_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/html/2401.12345" in url:
            return httpx.Response(
                200, text=SAMPLE_ARXIV_HTML, headers={"content-type": "text/html; charset=utf-8"}
            )
        if "/html/2305.99999" in url:
            # Older paper has no official HTML -> triggers pypdf fallback!
            return httpx.Response(404)
        if "/pdf/2305.99999" in url:
            return httpx.Response(
                200, content=pdf_bytes, headers={"content-type": "application/pdf"}
            )
        return httpx.Response(404)

    svc = LiteratureService(
        repo=repo,
        paths=workspace,
        config=LiteratureConfig(openalex_mailto="test@uni.edu"),
        openalex_transport=httpx.MockTransport(openalex_handler),
        arxiv_transport=httpx.MockTransport(arxiv_handler),
        crossref_transport=httpx.MockTransport(crossref_handler),
        fulltext_transport=httpx.MockTransport(fulltext_handler),
    )

    saved = svc.search_and_verify("sparse attention", verify_limit=10)
    by_title = {p["title"]: p for p in saved}

    # Layer 1: DOI / arXiv verification
    assert by_title["Attention Is All You Need"]["verification_status"] == "verified_doi"
    assert by_title["Sparse KV Cache Compression for Long-Context Transformers"]["verification_status"] == "verified_arxiv"
    assert by_title["Hallucinated Quantum Gravity Solver"]["verification_status"] == "mismatch"
    assert by_title["Fabricated Paper With Fake DOI"]["verification_status"] == "unverified"

    # library.bib MUST ONLY contain verified papers (never mismatch or fake DOI!)
    bib_text = workspace.bibtex_path.read_text(encoding="utf-8")
    assert "Attention Is All You Need" in bib_text
    assert "Sparse KV Cache Compression" in bib_text
    assert "Hallucinated Quantum Gravity Solver" not in bib_text
    assert "Fabricated Paper With Fake DOI" not in bib_text

    # Full-text reading: HTML preferred for 2401.12345, PDF fallback for 2305.99999
    sparse_id = by_title["Sparse KV Cache Compression for Long-Context Transformers"]["paper_id"]
    ft_html = svc.read_fulltext(sparse_id)
    assert ft_html is not None
    assert ft_html.source == "html"
    assert r"\text{Softmax}(QK^T/\sqrt{d})" in ft_html.text
    assert "| SparseKV | 4.2x | 91.5% |" in ft_html.text

    legacy_id = by_title["Legacy PDF-Only Benchmark Study"]["paper_id"]
    ft_pdf = svc.read_fulltext(legacy_id)
    assert ft_pdf is not None
    assert ft_pdf.source == "pdf"
    assert "77.3 percent baseline accuracy" in ft_pdf.text

    # Layer 2 Anti-Hallucination: real paper + genuine HTML table/text snippet -> VERIFIED
    good_claim = svc.record_grounded_claim(
        paper_id=sparse_id,
        claim_text="SparseKV achieves 88.4% exact match on RULER 128k with 2.7x speedup.",
        evidence_snippet="On RULER 128k, SparseKV attains 88.4% exact match while cutting latency by 2.7x.",
        section="Section 2",
    )
    assert good_claim["ok"] is True
    assert good_claim["snippet_verified"] is True
    assert good_claim["source_tier"] == "full_html"

    # Layer 2 Anti-Hallucination: real paper + FABRICATED number ("99.9%") -> REJECTED & logged!
    bad_claim = svc.record_grounded_claim(
        paper_id=sparse_id,
        claim_text="SparseKV achieves 99.9% exact match on RULER 128k.",
        evidence_snippet="SparseKV attains 99.9% exact match on RULER 128k.",
        section="Section 2",
    )
    assert bad_claim["ok"] is False
    assert bad_claim["snippet_verified"] is False
    failures = repo.list_failures()
    assert any(f["category"] == "citation_error" for f in failures)

    # Inline text citation audit catches bogus keys & fake DOIs
    vaswani_id = by_title["Attention Is All You Need"]["paper_id"]
    prose = (
        f"Building on [@{vaswani_id}] and [@nonexistent2026], "
        "see also 10.9999/nonexistent for comparison."
    )
    audit = audit_text_citations(repo, prose)
    assert audit.ok is False
    assert vaswani_id in audit.verified_paper_ids
    assert len(audit.violations) == 2
    assert "[@nonexistent2026 UNVERIFIED]" in audit.annotated_text
    assert "10.9999/nonexistent [UNVERIFIED]" in audit.annotated_text
    svc.close()


def test_openalex_429_rate_limit_surfaces_warning_and_falls_back_to_arxiv(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    messages: list[str] = []

    def oa_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": "Rate limit exceeded", "message": "Anonymous search temporarily limited"},
        )

    svc = LiteratureService(
        repo=repo,
        paths=workspace,
        config=LiteratureConfig(),
        openalex_transport=httpx.MockTransport(oa_429),
        arxiv_transport=httpx.MockTransport(lambda req: httpx.Response(200, text=SAMPLE_ARXIV_XML)),
        crossref_transport=httpx.MockTransport(lambda req: httpx.Response(404)),
    )
    saved = svc.search_and_verify("kv cache compression", on_progress=messages.append)
    assert len(saved) == 2
    assert all(p["verification_status"] == "verified_arxiv" for p in saved)
    assert any("429" in m and "OpenAlex" in m for m in messages)
    svc.close()
