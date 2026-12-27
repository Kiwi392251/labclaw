"""Deterministic 16:9 academic python-pptx renderer with aspect-ratio image fitting and DOI footnotes."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

from labclaw.db.repository import Repository
from labclaw.ppt.aggregator import WeeklyEvidenceBundle
from labclaw.ppt.spec import DeckSpec, KPICard, SlideSpec

# Academic palette (16:9 widescreen)
SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.5

C_CANVAS = RGBColor(0xFA, 0xFB, 0xFD)
C_NAVY = RGBColor(0x1B, 0x36, 0x5D)
C_BLUE = RGBColor(0x2B, 0x6C, 0xB0)
C_BURGUNDY = RGBColor(0x9B, 0x2C, 0x2C)
C_INK = RGBColor(0x1A, 0x20, 0x2C)
C_SLATE = RGBColor(0x4A, 0x55, 0x68)
C_MUTED = RGBColor(0x71, 0x80, 0x96)
C_BORDER = RGBColor(0xD8, 0xE1, 0xEC)
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)
C_ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _font_for_lang(lang: str) -> str:
    return "PingFang SC" if lang == "zh" else "Calibri"


def _apply_font(run, font_name: str, *, size_pt: int, color: RGBColor, bold: bool = False) -> None:
    """Set both Latin (<a:latin>) and East Asian (<a:ea>) font slots for PowerPoint/WPS/LibreOffice."""
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = OxmlElement("a:ea")
        rPr.append(ea)
    ea.set("typeface", font_name)


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    fill: RGBColor,
    line: RGBColor | None = None,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.shadow.inherit = False
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(0.75)
    return shape


def _default_kpis(bundle: WeeklyEvidenceBundle, lang: str) -> list[KPICard]:
    zh = lang == "zh"
    second_kpi = (
        KPICard(
            label="代码提交" if zh else "Git Commits",
            value=str(bundle.kpis.get("code_commits", len(bundle.code_changes))),
        )
        if bundle.code_changes and bundle.kpis.get("verified_claims", 0) == 0
        else KPICard(
            label="原文核验论据" if zh else "Grounded Claims",
            value=str(bundle.kpis.get("verified_claims", 0)),
        )
    )
    paper_label = (
        ("本地文献" if zh else "Local Papers")
        if (bundle.kpis.get("verified_papers", 0) == 0 and bundle.papers)
        else ("已验真文献" if zh else "Verified Papers")
    )
    return [
        KPICard(label=paper_label, value=str(len(bundle.papers))),
        second_kpi,
        KPICard(
            label="完成/总实验" if zh else "Experiments",
            value=f"{bundle.kpis.get('experiments_completed', 0)}/{bundle.kpis.get('experiments_total', 0)}",
        ),
        KPICard(label="失败复盘" if zh else "Failures Logged", value=str(bundle.kpis.get("failures", 0))),
    ]


def _default_section_eyebrow(layout: str, lang: str) -> str:
    zh = lang == "zh"
    mapping = {
        "overview": "01 · 本周总览" if zh else "01 · OVERVIEW",
        "literature_grid": "02 · 已验真文献" if zh else "02 · VERIFIED LITERATURE",
        "experiment_figure": "03 · 实验图表" if zh else "03 · EXPERIMENT RESULTS",
        "metrics_table": "03 · 实验指标对比" if zh else "03 · METRICS SUMMARY",
        "failure_retro": "04 · 失败与踩坑复盘" if zh else "04 · FAILURE RETROSPECTIVE",
        "next_steps": "05 · 下周计划" if zh else "05 · NEXT STEPS",
    }
    return mapping.get(layout, "")


def _fallback_metrics_table(bundle: WeeklyEvidenceBundle, lang: str) -> tuple[list[str], list[list[str]]]:
    zh = lang == "zh"
    metric_exps = [
        e for e in bundle.experiments if any(isinstance(v, (int, float, str, bool)) for v in e.metrics.values())
    ]
    if not metric_exps:
        if not bundle.experiments:
            return [], []
        headers = ["实验名称", "运行环境", "状态", "摘要"] if zh else ["Experiment", "Target", "Status", "Summary"]
        rows = [
            [e.title[:34], e.execution_target[:18], e.status, (e.summary or e.hypothesis or "-")[:48]]
            for e in bundle.experiments[:6]
        ]
        return headers, rows

    keys: list[str] = []
    for e in metric_exps:
        for k, v in e.metrics.items():
            if isinstance(v, (int, float, str, bool)) and k not in keys:
                keys.append(k)
    top_keys = keys[:3]
    headers = (["实验名称", "环境", "状态", *top_keys] if zh else ["Experiment", "Target", "Status", *top_keys])
    rows = []
    for e in metric_exps[:6]:
        vals = [
            f"{e.metrics[k]:.4g}" if isinstance(e.metrics.get(k), float) else str(e.metrics.get(k, "-"))[:22]
            for k in top_keys
        ]
        rows.append([e.title[:32], e.execution_target[:16], e.status, *vals])
    return headers, rows


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    *,
    font_name: str,
    font_size: int,
    color: RGBColor = C_INK,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    _apply_font(run, font_name, size_pt=font_size, color=color, bold=bold)
    return tb


def _add_bullets_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    bullets: list[str],
    *,
    font_name: str,
    font_size: int = 15,
    color: RGBColor = C_INK,
    max_items: int = 6,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    items = bullets[:max_items]
    for idx, text in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        p.line_spacing = 1.2
        r_dot = p.add_run()
        r_dot.text = "▪  "
        _apply_font(r_dot, font_name, size_pt=font_size, color=C_BLUE, bold=True)

        r_txt = p.add_run()
        r_txt.text = text[:220]
        _apply_font(r_txt, font_name, size_pt=font_size, color=color)


def _add_contained_picture(
    slide,
    image_path: Path,
    box_left: float,
    box_top: float,
    box_w: float,
    box_h: float,
) -> None:
    """Place an image centered inside a bounding box preserving exact aspect ratio."""
    with Image.open(image_path) as im:
        iw, ih = im.size
    if iw <= 0 or ih <= 0:
        return
    scale = min(box_w / iw, box_h / ih)
    disp_w = iw * scale
    disp_h = ih * scale
    x = box_left + (box_w - disp_w) / 2.0
    y = box_top + (box_h - disp_h) / 2.0
    slide.shapes.add_picture(str(image_path), Inches(x), Inches(y), Inches(disp_w), Inches(disp_h))


def _resolve_footnotes(
    paper_ids: list[str], bundle: WeeklyEvidenceBundle, repo: Repository | None
) -> str:
    pmap = bundle.paper_map()
    parts: list[str] = []
    for pid in paper_ids[:3]:
        if pid in pmap:
            parts.append(pmap[pid].citation_footnote(style=bundle.cite_style))
        elif repo is not None:
            row = repo.get_paper(pid)
            if row and row["verification_status"] in {"verified_doi", "verified_arxiv"}:
                from labclaw.literature.models import format_citation

                parts.append(format_citation(row, style=bundle.cite_style))
    return "   •   ".join(parts)


def _add_chrome(
    slide,
    spec: SlideSpec,
    *,
    slide_num: int,
    total_slides: int,
    font_name: str,
    bundle: WeeklyEvidenceBundle,
    repo: Repository | None,
    accent: RGBColor = C_NAVY,
) -> None:
    _set_bg(slide, C_CANVAS)
    # Top slim accent bar
    _add_rect(slide, 0.0, 0.0, SLIDE_W_IN, 0.09, fill=accent)
    # Section eyebrow (auto-populated from layout if LLM omitted it)
    eyebrow = spec.section or _default_section_eyebrow(spec.layout, "zh" if font_name == "PingFang SC" else "en")
    if eyebrow:
        _add_textbox(
            slide, 0.65, 0.24, 9.5, 0.28, eyebrow.upper(),
            font_name=font_name, font_size=10, color=accent, bold=True,
        )
    # Slide title
    _add_textbox(
        slide, 0.65, 0.50, 11.8, 0.56, spec.title[:84],
        font_name=font_name, font_size=24, color=C_NAVY, bold=True,
    )
    if spec.subtitle:
        _add_textbox(
            slide, 0.65, 1.04, 11.8, 0.28, spec.subtitle[:110],
            font_name=font_name, font_size=11, color=C_SLATE,
        )
    # Hairline separator
    _add_rect(slide, 0.65, 1.34, 12.03, 0.015, fill=C_BORDER)

    # Bottom verified DOI citation footer + slide number
    _add_rect(slide, 0.65, 6.72, 12.03, 0.012, fill=C_BORDER)
    footnote = _resolve_footnotes(spec.paper_ids, bundle, repo)
    if footnote:
        _add_textbox(
            slide, 0.65, 6.80, 11.1, 0.48, footnote[:240],
            font_name=font_name, font_size=9, color=C_MUTED,
        )
    else:
        _add_textbox(
            slide, 0.65, 6.84, 9.0, 0.35, f"{bundle.project_name} · {bundle.date_range_label}",
            font_name=font_name, font_size=9, color=C_MUTED,
        )
    _add_textbox(
        slide, 11.85, 6.84, 0.85, 0.35, f"{slide_num} / {total_slides}",
        font_name=font_name, font_size=10, color=C_SLATE, align=PP_ALIGN.RIGHT,
    )


def _render_cover(
    slide, deck: DeckSpec, spec: SlideSpec, bundle: WeeklyEvidenceBundle, font_name: str
) -> None:
    _set_bg(slide, C_NAVY)
    # Subtle left vertical accent bar
    _add_rect(slide, 0.0, 0.0, 0.28, SLIDE_H_IN, fill=C_BLUE)

    eyebrow = deck.lab_name or ("WEEKLY RESEARCH REPORT" if deck.lang == "en" else "学术组会周报")
    _add_textbox(
        slide, 0.95, 1.15, 11.2, 0.40, eyebrow.upper(),
        font_name=font_name, font_size=13, color=RGBColor(0x90, 0xCD, 0xF4), bold=True,
    )
    _add_textbox(
        slide, 0.95, 1.70, 11.4, 1.50, spec.title[:90],
        font_name=font_name, font_size=36, color=C_WHITE, bold=True,
    )
    sub = spec.subtitle or deck.date_range
    if sub:
        _add_textbox(
            slide, 0.95, 3.25, 11.2, 0.55, sub,
            font_name=font_name, font_size=18, color=RGBColor(0xCB, 0xD5, 0xE0),
        )
    meta_parts = [p for p in (deck.author, deck.lab_name) if p]
    if deck.date_range and deck.date_range not in (sub or ""):
        meta_parts.append(deck.date_range)
    if meta_parts:
        _add_textbox(
            slide, 0.95, 3.92, 11.2, 0.40, "  |  ".join(meta_parts),
            font_name=font_name, font_size=13, color=RGBColor(0xA0, 0xAE, 0xC0),
        )

    # Always render grounded KPI strip along the lower band (auto-width to span full row cleanly)
    kpis = (spec.kpis or _default_kpis(bundle, deck.lang))[:4]
    if kpis:
        total_w = 11.44
        gap = 0.28
        n = len(kpis)
        card_w = (total_w - gap * (n - 1)) / n
        start_x = 0.95
        y = 5.10
        for idx, card in enumerate(kpis):
            x = start_x + idx * (card_w + gap)
            _add_rect(slide, x, y, card_w, 1.35, fill=RGBColor(0x23, 0x45, 0x74), line=RGBColor(0x3B, 0x62, 0x94))
            _add_textbox(
                slide, x + 0.18, y + 0.18, card_w - 0.36, 0.60, card.value,
                font_name=font_name, font_size=28, color=C_WHITE, bold=True,
            )
            _add_textbox(
                slide, x + 0.18, y + 0.84, card_w - 0.36, 0.36, card.label,
                font_name=font_name, font_size=11, color=RGBColor(0xCB, 0xD5, 0xE0),
            )


def _render_table(
    slide,
    headers: list[str],
    rows: list[list[str]],
    *,
    left: float,
    top: float,
    width: float,
    height: float,
    font_name: str,
    header_fill: RGBColor = C_NAVY,
) -> None:
    if not headers:
        return
    n_rows = 1 + len(rows[:6])
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table

    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = str(h_text)[:36]
        _apply_font(r, font_name, size_pt=12, color=C_WHITE, bold=True)

    for r_idx, row in enumerate(rows[:6], start=1):
        bg = C_CARD if r_idx % 2 == 1 else C_ROW_ALT
        for c_idx in range(n_cols):
            val = str(row[c_idx]) if c_idx < len(row) else "-"
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = val[:110]
            _apply_font(r, font_name, size_pt=11, color=C_INK)


def render_deck_to_pptx(
    deck: DeckSpec,
    bundle: WeeklyEvidenceBundle,
    repo: Repository | None,
    output_path: Path,
    *,
    template_path: Path | None = None,
) -> Path:
    """Render a validated DeckSpec into a polished 16:9 academic .pptx file."""
    if template_path and template_path.is_file():
        prs = Presentation(str(template_path))
    else:
        prs = Presentation()
        prs.slide_width = Inches(SLIDE_W_IN)
        prs.slide_height = Inches(SLIDE_H_IN)

    # Use blank slide layout (fallback to last layout if custom template differs)
    blank_layout = prs.slide_layouts[6] if len(prs.slide_layouts) > 6 else prs.slide_layouts[-1]
    font_name = _font_for_lang(deck.lang)
    fig_map = bundle.figure_map()
    total = len(deck.slides)

    for idx, spec in enumerate(deck.slides, start=1):
        slide = prs.slides.add_slide(blank_layout)

        if spec.layout == "cover":
            _render_cover(slide, deck, spec, bundle, font_name)
        elif spec.layout == "overview":
            _add_chrome(slide, spec, slide_num=idx, total_slides=total, font_name=font_name, bundle=bundle, repo=repo)
            # Top KPI cards (dynamically span full 12.03 in width for 1..4 cards)
            kpis = (spec.kpis or _default_kpis(bundle, deck.lang))[:4]
            total_w = 12.03
            gap = 0.25
            n = max(1, len(kpis))
            card_w = (total_w - gap * (n - 1)) / n
            for k_i, kpi in enumerate(kpis):
                x = 0.65 + k_i * (card_w + gap)
                _add_rect(slide, x, 1.55, card_w, 1.15, fill=C_CARD, line=C_BORDER)
                _add_textbox(
                    slide, x + 0.18, 1.65, card_w - 0.36, 0.50, kpi.value,
                    font_name=font_name, font_size=24, color=C_BLUE, bold=True,
                )
                _add_textbox(
                    slide, x + 0.18, 2.22, card_w - 0.36, 0.34, kpi.label,
                    font_name=font_name, font_size=11, color=C_SLATE,
                )
            _add_rect(slide, 0.65, 2.95, 12.03, 3.55, fill=C_CARD, line=C_BORDER)
            _add_bullets_box(slide, 0.90, 3.18, 11.5, 3.15, spec.bullets, font_name=font_name, font_size=16)

        elif spec.layout == "literature_grid":
            _add_chrome(slide, spec, slide_num=idx, total_slides=total, font_name=font_name, bundle=bundle, repo=repo)
            items = spec.bullets[:3]
            card_h = 1.50
            gap = 0.20
            for b_i, text in enumerate(items):
                y = 1.55 + b_i * (card_h + gap)
                _add_rect(slide, 0.65, y, 12.03, card_h, fill=C_CARD, line=C_BORDER)
                _add_rect(slide, 0.65, y, 0.10, card_h, fill=C_BLUE)
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                if len(lines) >= 2:
                    box = slide.shapes.add_textbox(
                        Inches(0.92), Inches(y + 0.18), Inches(11.55), Inches(card_h - 0.30)
                    )
                    tf = box.text_frame
                    tf.word_wrap = True
                    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)
                    p1 = tf.paragraphs[0]
                    p1.space_after = Pt(6)
                    r1 = p1.add_run()
                    r1.text = lines[0][:110]
                    _apply_font(r1, font_name, size_pt=14, color=C_NAVY, bold=True)

                    p2 = tf.add_paragraph()
                    r2 = p2.add_run()
                    r2.text = " ".join(lines[1:])[:130]
                    _apply_font(r2, font_name, size_pt=12, color=C_SLATE, bold=False)
                else:
                    _add_textbox(
                        slide, 0.92, y + 0.20, 11.55, card_h - 0.34, text[:200],
                        font_name=font_name, font_size=14, color=C_INK,
                    )

        elif spec.layout == "experiment_figure":
            _add_chrome(slide, spec, slide_num=idx, total_slides=total, font_name=font_name, bundle=bundle, repo=repo)
            # Left column: figure container (6.9 in wide)
            _add_rect(slide, 0.65, 1.55, 6.95, 4.55, fill=C_CARD, line=C_BORDER)
            fig = fig_map.get(spec.artifact_id or "")
            if fig and Path(fig.abs_path).is_file():
                _add_contained_picture(slide, Path(fig.abs_path), 0.78, 1.68, 6.69, 4.29)
            else:
                _add_textbox(
                    slide, 1.0, 3.5, 6.2, 0.5, "[Figure unavailable on disk]",
                    font_name=font_name, font_size=14, color=C_MUTED, align=PP_ALIGN.CENTER,
                )
            if spec.figure_caption:
                _add_textbox(
                    slide, 0.65, 6.18, 6.95, 0.42, spec.figure_caption[:110],
                    font_name=font_name, font_size=11, color=C_SLATE, align=PP_ALIGN.CENTER,
                )
            # Right column: structured takeaways & metrics card
            _add_rect(slide, 7.85, 1.55, 4.83, 4.95, fill=C_CARD, line=C_BORDER)
            _add_bullets_box(
                slide, 8.05, 1.75, 4.45, 4.60, spec.bullets,
                font_name=font_name, font_size=14, max_items=6,
            )

        elif spec.layout == "metrics_table":
            _add_chrome(slide, spec, slide_num=idx, total_slides=total, font_name=font_name, bundle=bundle, repo=repo)
            headers, rows = spec.table_headers, spec.table_rows
            if not headers or not rows:
                headers, rows = _fallback_metrics_table(bundle, deck.lang)
            if headers and rows:
                _render_table(
                    slide,
                    headers,
                    rows,
                    left=0.65,
                    top=1.60,
                    width=12.03,
                    height=4.85,
                    font_name=font_name,
                    header_fill=C_NAVY,
                )
            elif spec.bullets:
                _add_rect(slide, 0.65, 1.60, 12.03, 4.85, fill=C_CARD, line=C_BORDER)
                _add_bullets_box(slide, 0.95, 1.90, 11.4, 4.30, spec.bullets, font_name=font_name, font_size=15)

        elif spec.layout == "failure_retro":
            _add_chrome(
                slide, spec, slide_num=idx, total_slides=total, font_name=font_name,
                bundle=bundle, repo=repo, accent=C_BURGUNDY,
            )
            if spec.table_headers and spec.table_rows:
                _render_table(
                    slide,
                    spec.table_headers,
                    spec.table_rows,
                    left=0.65,
                    top=1.60,
                    width=12.03,
                    height=4.85,
                    font_name=font_name,
                    header_fill=C_BURGUNDY,
                )
            elif spec.bullets:
                items = spec.bullets[:4]
                card_h = 1.08
                gap = 0.16
                for b_i, text in enumerate(items):
                    y = 1.58 + b_i * (card_h + gap)
                    _add_rect(slide, 0.65, y, 12.03, card_h, fill=C_CARD, line=C_BORDER)
                    _add_rect(slide, 0.65, y, 0.10, card_h, fill=C_BURGUNDY)
                    _add_textbox(
                        slide, 0.92, y + 0.16, 11.55, card_h - 0.24, text[:240],
                        font_name=font_name, font_size=13, color=C_INK,
                    )
            elif bundle.failures:
                zh = deck.lang == "zh"
                f_headers = ["类型", "失败现象", "根因分析", "改进/教训"] if zh else ["Category", "Failure", "Root Cause", "Lesson"]
                f_rows = [
                    [f.category, f.summary[:68], (f.root_cause or "-")[:68], (f.lesson_learned or "-")[:68]]
                    for f in bundle.failures[:5]
                ]
                _render_table(
                    slide, f_headers, f_rows,
                    left=0.65, top=1.60, width=12.03, height=4.85,
                    font_name=font_name, header_fill=C_BURGUNDY,
                )

        else:  # next_steps
            _add_chrome(slide, spec, slide_num=idx, total_slides=total, font_name=font_name, bundle=bundle, repo=repo)
            _add_rect(slide, 0.65, 1.60, 12.03, 4.85, fill=C_CARD, line=C_BORDER)
            _add_bullets_box(slide, 0.95, 1.90, 11.4, 4.30, spec.bullets, font_name=font_name, font_size=16)

        # Attach Speaker Notes
        if spec.speaker_notes:
            notes_slide = slide.notes_slide
            notes_slide.notes_text_frame.text = spec.speaker_notes

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    return output_path
