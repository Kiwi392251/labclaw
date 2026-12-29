"""Full-text paper reader: arXiv official HTML first (tables + LaTeX math), pypdf fallback."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import httpx
from lxml import html as lxml_html
from pypdf import PdfReader

from labclaw.http import create_http_client
from labclaw.literature.models import normalize_arxiv_id


@dataclass
class FullTextResult:
    paper_id: str
    source: str  # "html" | "pdf"
    text: str
    extracted_text_path: str
    local_pdf_path: str | None = None
    html_url: str | None = None


def parse_arxiv_html_to_markdown(raw_html: str, *, max_chars: int = 24000) -> str:
    """Convert arXiv LaTeXML HTML5 to clean Markdown, preserving tables and TeX formulas."""
    doc = lxml_html.fromstring(raw_html)

    # Drop non-content chrome
    for xpath in ("//script", "//style", "//nav", "//footer", "//header", "//*[@class='ltx_page_footer']"):
        for el in doc.xpath(xpath):
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)

    # Replace <math> elements with original LaTeX from <annotation encoding="application/x-tex">
    for math_el in doc.xpath("//*[local-name()='math']"):
        tex_nodes = math_el.xpath(".//*[local-name()='annotation' and @encoding='application/x-tex']")
        tex = ""
        if tex_nodes and tex_nodes[0].text:
            tex = tex_nodes[0].text.strip()
        elif math_el.attrib.get("alttext"):
            tex = math_el.attrib["alttext"].strip()
        else:
            tex = " ".join(math_el.itertext()).strip()

        display = math_el.attrib.get("display", "inline")
        rendered = f" $${tex}$$ " if display == "block" else f" ${tex}$ "
        tail = math_el.tail or ""
        parent = math_el.getparent()
        if parent is not None:
            idx = list(parent).index(math_el)
            if idx == 0:
                parent.text = (parent.text or "") + rendered + tail
            else:
                prev = parent[idx - 1]
                prev.tail = (prev.tail or "") + rendered + tail
            parent.remove(math_el)

    # Locate main article body if present
    article_nodes = doc.xpath("//article") or doc.xpath("//main") or doc.xpath("//body")
    root = article_nodes[0] if article_nodes else doc

    blocks: list[str] = []

    def _render_table(tbl) -> str:
        rows_md: list[str] = []
        for tr in tbl.xpath(".//tr"):
            cells = [
                re.sub(r"\s+", " ", "".join(cell.itertext())).strip().replace("|", "\\|")
                for cell in tr.xpath("./th|./td")
            ]
            if cells:
                rows_md.append("| " + " | ".join(cells) + " |")
        if not rows_md:
            return ""
        if len(rows_md) >= 2:
            col_count = max(1, rows_md[0].count("|") - 1)
            sep = "| " + " | ".join(["---"] * col_count) + " |"
            rows_md.insert(1, sep)
        return "\n".join(rows_md)

    for el in root.iter():
        tag = el.tag.lower() if isinstance(el.tag, str) else ""
        if tag in {"h1", "h2", "h3", "h4"}:
            level = int(tag[1])
            heading = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
            if heading:
                blocks.append(f"{'#' * level} {heading}")
        elif tag == "table":
            # Avoid nested table duplication
            if el.xpath("ancestor::table"):
                continue
            md_tbl = _render_table(el)
            if md_tbl:
                blocks.append(md_tbl)
        elif tag == "p":
            if el.xpath("ancestor::table"):
                continue
            para = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
            if para:
                blocks.append(para)
        elif tag == "figcaption":
            cap = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
            if cap:
                blocks.append(f"*Caption:* {cap}")

    text = "\n\n".join(blocks).strip()
    if not text:
        text = re.sub(r"\s+", " ", "".join(root.itertext())).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 64].rsplit("\n", 1)[0] + "\n\n...[truncated to fulltext budget]"
    return text


def extract_pdf_bytes_to_text(pdf_bytes: bytes, *, max_chars: int = 24000) -> str:
    """Extract readable text from PDF bytes using pure-Python pypdf."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[str] = []
    total = 0
    for idx, page in enumerate(reader.pages, start=1):
        chunk = (page.extract_text() or "").strip()
        if not chunk:
            continue
        formatted = f"## Page {idx}\n\n{chunk}"
        pages.append(formatted)
        total += len(formatted)
        if total >= max_chars:
            break
    text = "\n\n".join(pages)
    if len(text) > max_chars:
        text = text[: max_chars - 64] + "\n\n...[truncated to fulltext budget]"
    return text


class FullTextReader:
    """Downloads and caches paper full text: prefers arXiv official HTML, falls back to pypdf."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        pdfs_dir: Path,
        max_chars: int = 24000,
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.pdfs_dir = pdfs_dir.resolve()
        self.pdfs_dir.mkdir(parents=True, exist_ok=True)
        self.max_chars = max_chars
        self._client = create_http_client(
            timeout=httpx.Timeout(connect=5.0, read=timeout, write=5.0, pool=5.0),
            headers={"User-Agent": "labclaw/0.1 (academic-research-cli)"},
            transport=transport,
            follow_redirects=True,
        )

    def fetch(self, paper: dict) -> FullTextResult | None:
        """Fetch full text for a paper (HTML first for arXiv papers, PDF fallback on 404/error)."""
        paper_id = str(paper["paper_id"])
        cached_md = self.pdfs_dir / f"{paper_id}.md"
        rel_md = str(cached_md.relative_to(self.workspace_root))

        # Return cached full text if already extracted
        if cached_md.is_file() and paper.get("full_text_source"):
            return FullTextResult(
                paper_id=paper_id,
                source=str(paper["full_text_source"]),
                text=cached_md.read_text(encoding="utf-8"),
                extracted_text_path=rel_md,
                local_pdf_path=paper.get("local_pdf_path"),
                html_url=paper.get("html_url"),
            )

        # 1) Try arXiv official HTML first (cleaner tables & exact LaTeX equations)
        html_url = paper.get("html_url")
        if not html_url and paper.get("arxiv_id"):
            base_id = normalize_arxiv_id(paper["arxiv_id"], strip_version=True)
            if base_id:
                html_url = f"https://arxiv.org/html/{base_id}"

        if html_url:
            try:
                resp = self._client.get(html_url)
                ctype = resp.headers.get("content-type", "").lower()
                if resp.status_code == 200 and "html" in ctype and len(resp.text) > 100:
                    md_text = parse_arxiv_html_to_markdown(resp.text, max_chars=self.max_chars)
                    if md_text.strip():
                        cached_md.write_text(md_text, encoding="utf-8")
                        return FullTextResult(
                            paper_id=paper_id,
                            source="html",
                            text=md_text,
                            extracted_text_path=rel_md,
                            html_url=html_url,
                        )
            except Exception:
                # Fall through cleanly to PDF extraction
                pass

        # 2) Fallback: download PDF and parse via pypdf
        pdf_url = paper.get("pdf_url")
        if not pdf_url and paper.get("arxiv_id"):
            pdf_url = f"https://arxiv.org/pdf/{paper['arxiv_id']}.pdf"
        if not pdf_url:
            return None

        try:
            pdf_resp = self._client.get(pdf_url)
            if pdf_resp.status_code != 200 or not pdf_resp.content:
                return None
            pdf_path = self.pdfs_dir / f"{paper_id}.pdf"
            pdf_path.write_bytes(pdf_resp.content)
            text = extract_pdf_bytes_to_text(pdf_resp.content, max_chars=self.max_chars)
            if not text.strip():
                return None
            cached_md.write_text(text, encoding="utf-8")
            return FullTextResult(
                paper_id=paper_id,
                source="pdf",
                text=text,
                extracted_text_path=rel_md,
                local_pdf_path=str(pdf_path.relative_to(self.workspace_root)),
                html_url=html_url,
            )
        except Exception:
            return None

    def close(self) -> None:
        self._client.close()
