"""Phase 2 tests: OpenAlex/arXiv retrieval, HTML-first+PDF fallback, DOI & evidence_snippet anti-hallucination."""

from __future__ import annotations

from pathlib import Path

import httpx

from labclaw.config import LiteratureConfig, WorkspacePaths
from labclaw.db import Repository
from labclaw.literature import (
    ArxivClient,
    LiteratureService,
    OpenAlexClient,
    PaperVerifier,
    audit_text_citations,
    format_citation,
    parse_arxiv_html_to_markdown,
    verify_external_file,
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

    saved = svc.search_and_verify("sparse attention", verify_limit=10, apply_relevance_filter=False)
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
    assert len(saved) == 1
    assert saved[0]["verification_status"] == "verified_arxiv"
    assert "Sparse KV Cache Compression" in saved[0]["title"]
    assert any("429" in m and "OpenAlex" in m for m in messages)
    svc.close()


def test_relevance_filter_drops_offtopic_arxiv_noise_on_non_cs_query(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    """Regression test: sports-science SUP pacing query must drop colloidal glass / earthquake / pruning noise."""
    noisy_arxiv = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2501.00001v1</id>
    <published>2025-01-01T00:00:00Z</published>
    <title>Aging Efficiency in Colloidal Glasses Under Shear Strategy</title>
    <summary>We analyze dynamic efficiency and shear strategy in dense colloidal glass systems.</summary>
    <author><name>Physicist One</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2501.00002v1</id>
    <published>2025-01-02T00:00:00Z</published>
    <title>Seismic Performance and Earthquake Engineering Strategy</title>
    <summary>Structural evaluation of earthquake damping efficiency and control strategy.</summary>
    <author><name>Engineer Two</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2501.00003v1</id>
    <published>2025-01-03T00:00:00Z</published>
    <title>Neural Network Pruning Training Efficiency Strategy</title>
    <summary>Improving deep learning training efficiency via magnitude pruning methods.</summary>
    <author><name>ML Three</name></author>
  </entry>
</feed>
"""

    def openalex_sup(request: httpx.Request) -> httpx.Response:
        if "search=" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W_SUP",
                            "display_name": "Stroke Rate and Pacing Efficiency in Stand-Up Paddleboarding",
                            "publication_year": 2020,
                            "doi": "https://doi.org/10.1234/sup.2020.01",
                            "cited_by_count": 42,
                            "authorships": [{"author": {"display_name": "Ben Schram"}}],
                            "abstract_inverted_index": {
                                "Elite": [0],
                                "paddleboarders": [1],
                                "optimized": [2],
                                "pacing": [3],
                                "at": [4],
                                "45": [5],
                                "strokes": [6],
                                "per": [7],
                                "minute.": [8],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(404)

    def crossref_sup(request: httpx.Request) -> httpx.Response:
        if "10.1234/sup.2020.01" in request.url.path.lower():
            return httpx.Response(
                200,
                json={"message": {"title": ["Stroke Rate and Pacing Efficiency in Stand-Up Paddleboarding"]}},
            )
        return httpx.Response(404)

    arxiv_called = {"count": 0}

    def arxiv_spy(request: httpx.Request) -> httpx.Response:
        arxiv_called["count"] += 1
        return httpx.Response(200, text=noisy_arxiv)

    svc = LiteratureService(
        repo=repo,
        paths=workspace,
        config=LiteratureConfig(),
        openalex_transport=httpx.MockTransport(openalex_sup),
        arxiv_transport=httpx.MockTransport(arxiv_spy),
        crossref_transport=httpx.MockTransport(crossref_sup),
    )

    # 1) Even with sources="both", all 3 off-topic arXiv papers are dropped before SQLite!
    messages: list[str] = []
    saved = svc.search_and_verify(
        "stand up paddle pacing strategy efficiency",
        sources="both",
        on_progress=messages.append,
    )
    assert len(saved) == 1
    assert "Stand-Up Paddleboarding" in saved[0]["title"]
    assert any("dropped 3 off-topic" in m for m in messages)
    bib = workspace.bibtex_path.read_text(encoding="utf-8")
    assert "Colloidal Glasses" not in bib
    assert "Earthquake Engineering" not in bib
    assert "Neural Network Pruning" not in bib

    # 2) With sources="openalex", arXiv is not queried at all!
    before = arxiv_called["count"]
    saved_oa = svc.search_and_verify("stand up paddle pacing", sources="openalex")
    assert arxiv_called["count"] == before
    assert len(saved_oa) == 1
    svc.close()


def test_retraction_guard_citation_styles_and_external_file_verify(
    repo: Repository, workspace: WorkspacePaths, tmp_path: Path
) -> None:
    def openalex_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "search=" in url_str:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W_RET",
                            "display_name": "Retracted KV Compression Claim",
                            "publication_year": 2024,
                            "doi": "https://doi.org/10.5555/retracted.oa.1",
                            "is_retracted": True,
                            "authorships": [{"author": {"display_name": "Bad Author"}}],
                        },
                        {
                            "id": "https://openalex.org/W_OK",
                            "display_name": "Valid KV Compression Benchmark",
                            "publication_year": 2024,
                            "doi": "https://doi.org/10.5555/valid.kv.1",
                            "is_retracted": False,
                            "authorships": [
                                {"author": {"display_name": "Alice Smith"}},
                                {"author": {"display_name": "Bob Jones"}},
                                {"author": {"display_name": "Carol Wu"}},
                                {"author": {"display_name": "Dan Li"}},
                            ],
                        },
                    ]
                },
            )
        if "10.5555/valid.kv.1" in url_str:
            return httpx.Response(
                200,
                json={
                    "display_name": "Valid KV Compression Benchmark",
                    "publication_year": 2024,
                    "doi": "https://doi.org/10.5555/valid.kv.1",
                    "is_retracted": False,
                },
            )
        return httpx.Response(404)

    def crossref_handler(request: httpx.Request) -> httpx.Response:
        if "10.5555/valid.kv.1" in request.url.path:
            return httpx.Response(
                200,
                json={"message": {"title": ["Valid KV Compression Benchmark"]}},
            )
        if "10.5555/retracted.cr.2" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "title": ["Crossref Retracted Paper"],
                        "update-to": [{"type": "retraction", "label": "Retraction Notice"}],
                    }
                },
            )
        return httpx.Response(404)

    # 1) OpenAlex is_retracted=True blocks paper from verified BibTeX
    svc = LiteratureService(
        repo=repo,
        paths=workspace,
        config=LiteratureConfig(),
        openalex_transport=httpx.MockTransport(openalex_handler),
        arxiv_transport=httpx.MockTransport(lambda req: httpx.Response(200, text="<feed xmlns='http://www.w3.org/2005/Atom'/>")),
        crossref_transport=httpx.MockTransport(crossref_handler),
    )
    saved = svc.search_and_verify("KV compression", sources="openalex")
    statuses = {p["doi"]: p["verification_status"] for p in saved}
    assert statuses["10.5555/retracted.oa.1"] == "retracted"
    assert statuses["10.5555/valid.kv.1"] == "verified_doi"
    bib_text = workspace.bibtex_path.read_text(encoding="utf-8")
    assert "Valid KV Compression Benchmark" in bib_text
    assert "Retracted KV Compression Claim" not in bib_text
    svc.close()

    # 2) Deterministic GB/T 7714-2015 and APA 7th formatting
    valid_rec = [p for p in saved if p["doi"] == "10.5555/valid.kv.1"][0]
    gb = format_citation(valid_rec, style="gbt7714")
    apa = format_citation(valid_rec, style="apa7")
    assert "et al." in gb and "DOI:10.5555/valid.kv.1" in gb
    assert "Smith, A." in apa and "https://doi.org/10.5555/valid.kv.1" in apa

    # 3) External .bib verification catches valid, Crossref-retracted, and fabricated DOIs
    bib_file = tmp_path / "draft.bib"
    bib_file.write_text(
        """@article{good2024,
  title = {Valid KV Compression Benchmark},
  author = {Alice Smith},
  year = {2024},
  doi = {10.5555/valid.kv.1}
}
@article{retracted2024,
  title = {Crossref Retracted Paper},
  author = {Someone},
  year = {2024},
  doi = {10.5555/retracted.cr.2}
}
@article{fake2025,
  title = {Completely Hallucinated Paper},
  author = {Nobody},
  year = {2025},
  doi = {10.9999/does.not.exist}
}
""",
        encoding="utf-8",
    )
    oa = OpenAlexClient(retry_delay=0.0, transport=httpx.MockTransport(openalex_handler))
    ax = ArxivClient(retry_delay=0.0, transport=httpx.MockTransport(lambda req: httpx.Response(200, text="<feed xmlns='http://www.w3.org/2005/Atom'/>")))
    verifier = PaperVerifier(openalex=oa, arxiv=ax, crossref_transport=httpx.MockTransport(crossref_handler))
    report = verify_external_file(bib_file, verifier=verifier, verify_online=True)
    verifier.close()
    oa.close()
    ax.close()

    assert report["total"] == 3
    assert report["verified"] == 1
    assert report["retracted"] == 1
    assert report["unverified"] == 1
    assert report["ok"] is False


def test_relevance_filter_rejects_broad_llm_noise_like_yiddish_and_arabic_models() -> None:
    from labclaw.literature.models import PaperCandidate
    from labclaw.literature.service import filter_and_rank_candidates

    candidates = [
        PaperCandidate(
            title="Yiddish-GPT: A Pretrained Large Language Model for Yiddish",
            abstract="We train a transformer-based LLM for low-resource Yiddish text generation.",
            citation_count=40,
        ),
        PaperCandidate(
            title="AraLLM: Benchmarking Arabic Large Language Models",
            abstract="Comprehensive evaluation of Arabic LLMs across NLP tasks.",
            citation_count=120,
        ),
        PaperCandidate(
            title="L2 CPU Cache Prefetching Policies for Embedded Cores",
            abstract="Hardware cache replacement policy without neural networks.",
            citation_count=55,
        ),
        PaperCandidate(
            title="KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization",
            abstract="We study KV cache compression via 4-bit quantization during long-context inference.",
            citation_count=90,
        ),
        PaperCandidate(
            title="H2O: Heavy-Hitter Oracle for Efficient KV Cache Compression",
            abstract="Dynamic KV cache eviction preserves accuracy while compressing memory.",
            citation_count=300,
        ),
    ]

    kept, dropped = filter_and_rank_candidates(candidates, "kv cache compression llm", limit=10)
    titles = [c.title for c in kept]
    assert dropped == 3
    assert len(kept) == 2
    assert any("H2O" in t for t in titles)
    assert any("KVQuant" in t for t in titles)
    assert all("Yiddish" not in t and "Arabic" not in t and "CPU Cache" not in t for t in titles)


def test_http_client_handles_malformed_and_socks_proxy_env_vars(monkeypatch) -> None:
    from labclaw.http import create_http_client

    # 1) Scheme-less host:port proxy -> normalized to http:// without traceback
    monkeypatch.setenv("HTTP_PROXY", "127.0.0.1:7890")
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("ALL_PROXY", raising=False)
    c1 = create_http_client(timeout=5.0)
    c1.close()

    # 2) Unsupported socks5h proxy without socksio + valid HTTP_PROXY -> salvages HTTP proxy cleanly
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("ALL_PROXY", "socks5h://127.0.0.1:7891")
    c2 = create_http_client(timeout=5.0)
    c2.close()

    # 3) Completely invalid proxy URL -> falls back to direct connection cleanly
    monkeypatch.setenv("HTTP_PROXY", "not-a-valid-scheme://???")
    monkeypatch.setenv("HTTPS_PROXY", "bad-proxy-value")
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:7891")
    c3 = create_http_client(timeout=5.0)
    c3.close()


def test_verify_external_markdown_detects_title_mismatch_and_arxiv_doi_fallback(tmp_path: Path) -> None:
    from labclaw.literature.arxiv import ArxivClient
    from labclaw.literature.citation_guard import verify_external_file
    from labclaw.literature.openalex import OpenAlexClient
    from labclaw.literature.verifier import PaperVerifier

    md_file = tmp_path / "draft.md"
    md_file.write_text(
        """# References

- "Completely Fabricated Quantum Paper About Mars" (DOI: 10.1038/s41586-021-03819-2)
- Vaswani et al. (2017). Totally Wrong Title For Attention Paper. NeurIPS. https://doi.org/10.48550/arXiv.1706.03762
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- See https://doi.org/10.1038/s41586-020-2649-2
""",
        encoding="utf-8",
    )

    def crossref_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "10.1038/s41586-021-03819-2" in path:
            return httpx.Response(200, json={"message": {"title": ["Highly accurate protein structure prediction with AlphaFold"]}})
        if "10.1038/s41586-020-2649-2" in path:
            return httpx.Response(200, json={"message": {"title": ["Array programming with NumPy"]}})
        return httpx.Response(404, json={"status": "failed"})

    # Simulate OpenAlex 429 rate-limit on 10.48550/arXiv.1706.03762 so arXiv fallback MUST kick in!
    oa = OpenAlexClient(retry_delay=0.0, transport=httpx.MockTransport(lambda req: httpx.Response(429, json={})))

    def arxiv_handler(request: httpx.Request) -> httpx.Response:
        if "1706.03762" in str(request.url):
            xml = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <title>Attention Is All You Need</title>
    <summary>The dominant sequence transduction models...</summary>
    <published>2017-06-12T17:57:34Z</published>
    <author><name>Ashish Vaswani</name></author>
  </entry>
</feed>"""
            return httpx.Response(200, text=xml)
        return httpx.Response(200, text="<feed xmlns='http://www.w3.org/2005/Atom'/>")

    ax = ArxivClient(retry_delay=0.0, transport=httpx.MockTransport(arxiv_handler))
    verifier = PaperVerifier(openalex=oa, arxiv=ax, crossref_transport=httpx.MockTransport(crossref_handler))
    report = verify_external_file(md_file, verifier=verifier, verify_online=True)
    verifier.close()
    oa.close()
    ax.close()

    by_ref = {it["ref"]: it for it in report["items"]}
    assert report["ok"] is False
    assert report["mismatch"] == 2
    assert report["verified"] == 2
    assert by_ref["doi:10.1038/s41586-021-03819-2"]["status"] == "mismatch"
    assert by_ref["doi:10.48550/arxiv.1706.03762"]["status"] == "mismatch"
    assert by_ref["arXiv:1706.03762"]["status"] == "verified_arxiv"
    assert by_ref["doi:10.1038/s41586-020-2649-2"]["status"] == "verified_doi"


def test_verify_preserves_duplicate_doi_entries_and_caches_registry_lookup(tmp_path: Path) -> None:
    """Duplicate DOI across valid + mismatched entries must NEVER swallow the mismatched entry."""
    from labclaw.literature.arxiv import ArxivClient
    from labclaw.literature.citation_guard import verify_external_file
    from labclaw.literature.openalex import OpenAlexClient
    from labclaw.literature.verifier import PaperVerifier

    md_file = tmp_path / "dup_doi.md"
    md_file.write_text(
        """# Paper Draft

- "Highly accurate protein structure prediction with AlphaFold" (DOI: 10.1038/s41586-021-03819-2)
- "Completely Wrong Paper About Underwater Basket Weaving" (DOI: 10.1038/s41586-021-03819-2)
""",
        encoding="utf-8",
    )

    crossref_calls = {"count": 0}

    def crossref_handler(request: httpx.Request) -> httpx.Response:
        crossref_calls["count"] += 1
        return httpx.Response(
            200,
            json={"message": {"title": ["Highly accurate protein structure prediction with AlphaFold"]}},
        )

    oa = OpenAlexClient(retry_delay=0.0, transport=httpx.MockTransport(lambda req: httpx.Response(404, json={})))
    ax = ArxivClient(retry_delay=0.0, transport=httpx.MockTransport(lambda req: httpx.Response(200, text="<feed xmlns='http://www.w3.org/2005/Atom'/>")))
    verifier = PaperVerifier(openalex=oa, arxiv=ax, crossref_transport=httpx.MockTransport(crossref_handler))
    report = verify_external_file(md_file, verifier=verifier, verify_online=True)
    verifier.close()
    oa.close()
    ax.close()

    assert report["total"] == 2
    assert report["verified"] == 1
    assert report["mismatch"] == 1
    assert report["ok"] is False
    # Registry lookup cached so duplicate DOI only hit Crossref once!
    assert crossref_calls["count"] == 1
    assert report["items"][0]["status"] == "verified_doi"
    assert report["items"][1]["status"] == "mismatch"


def test_openalex_429_falls_back_to_crossref_full_discipline_search(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    """When OpenAlex returns 429 and arXiv has 0 hits (non-CS topic), Crossref search rescues retrieval."""
    from labclaw.config import LiteratureConfig
    from labclaw.literature.service import LiteratureService

    def crossref_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/works":
            return httpx.Response(
                200,
                json={
                    "message": {
                        "items": [
                            {
                                "DOI": "10.1080/02640414.2020.1750001",
                                "title": ["Stand up paddleboarding stroke efficiency and pacing strategy"],
                                "author": [{"given": "Jane", "family": "Schram"}],
                                "published-print": {"date-parts": [[2020]]},
                                "container-title": ["Journal of Sports Sciences"],
                                "abstract": "<jats:p>We analyze stand up paddleboarding stroke efficiency across cadences.</jats:p>",
                                "is-referenced-by-count": 42,
                            }
                        ]
                    }
                },
            )
        if "10.1080/02640414.2020.1750001" in request.url.path:
            return httpx.Response(
                200,
                json={"message": {"title": ["Stand up paddleboarding stroke efficiency and pacing strategy"]}},
            )
        return httpx.Response(404, json={})

    progress_msgs: list[str] = []
    svc = LiteratureService(
        repo=repo,
        paths=workspace,
        config=LiteratureConfig(),
        openalex_transport=httpx.MockTransport(lambda req: httpx.Response(429, json={"error": "rate limit"})),
        arxiv_transport=httpx.MockTransport(
            lambda req: httpx.Response(200, text="<feed xmlns='http://www.w3.org/2005/Atom'/>")
        ),
        crossref_transport=httpx.MockTransport(crossref_handler),
    )
    try:
        papers = svc.search_and_verify(
            "stand up paddleboarding stroke efficiency",
            limit_per_source=5,
            verify_limit=5,
            sources="both",
            on_progress=progress_msgs.append,
        )
    finally:
        svc.close()

    assert len(papers) == 1
    assert papers[0]["verification_status"] == "verified_doi"
    assert papers[0]["doi"] == "10.1080/02640414.2020.1750001"
    assert any("Crossref" in m for m in progress_msgs)
    assert any("OPENALEX_API_KEY" in m for m in progress_msgs)
