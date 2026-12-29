"""Deterministic 16:9 university academic python-pptx renderer with top section nav, Booktabs tables & DOI footnotes."""

from __future__ import annotations

import re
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
from labclaw.ppt.themes import DEFAULT_THEME, PPTTheme, resolve_theme

# Standard 16:9 widescreen academic geometry
SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.5
NAV_H_IN = 0.62


def _font_for_lang(lang: str) -> tuple[str, str]:
    """Return (latin_font, east_asian_font) pair for clean cross-platform PowerPoint/WPS/LibreOffice rendering."""
    if lang == "zh":
        return "Arial", "PingFang SC"
    return "Arial", "PingFang SC"


def _apply_font(
    run,
    fonts: tuple[str, str],
    *,
    size_pt: float,
    color: RGBColor,
    bold: bool = False,
) -> None:
    """Set both Latin (<a:latin>) and East Asian (<a:ea>) font slots explicitly."""
    latin_font, ea_font = fonts
    run.font.name = latin_font
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = OxmlElement("a:ea")
        rPr.append(ea)
    ea.set("typeface", ea_font)


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _strip_shape_shadow(shape) -> None:
    """Clear default Office effectRef shadow so flat academic rules and cards render razor-sharp."""
    sp = shape._element
    spPr = sp.find(qn("p:spPr"))
    if spPr is not None and spPr.find(qn("a:effectLst")) is None:
        spPr.append(OxmlElement("a:effectLst"))
    style = sp.find(qn("p:style"))
    if style is not None:
        eff = style.find(qn("a:effectRef"))
        if eff is not None:
            eff.set("idx", "0")


def _add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    fill: RGBColor,
    line: RGBColor | None = None,
    line_pt: float = 0.75,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.shadow.inherit = False
    _strip_shape_shadow(shape)
    if rounded and shape.adjustments:
        shape.adjustments[0] = 0.5
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_pt)
    return shape


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    *,
    fonts: tuple[str, str],
    font_size: float,
    color: RGBColor,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float | None = None,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    if line_spacing is not None:
        p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    _apply_font(run, fonts, size_pt=font_size, color=color, bold=bold)
    return tb


def _add_bullets_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    bullets: list[str],
    *,
    fonts: tuple[str, str],
    theme: PPTTheme,
    font_size: float = 16.0,
    marker: str = "▸  ",
    marker_color: RGBColor | None = None,
    space_after_pt: float = 11.0,
    line_spacing: float = 1.24,
    max_items: int = 6,
    bold_lead_in: bool = True,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    items = bullets[:max_items]
    m_col = marker_color or theme.secondary
    for idx, raw_text in enumerate(items):
        text = raw_text[:220]
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after_pt)
        p.line_spacing = line_spacing

        r_dot = p.add_run()
        r_dot.text = marker
        _apply_font(r_dot, fonts, size_pt=font_size, color=m_col, bold=True)

        # Auto-bold concise lead-in phrases before "：" or ": " for rapid advisor scanning
        lead_match = re.match(r"^([^：:\n]{2,26}[：:])\s*(.+)$", text) if bold_lead_in else None
        if lead_match:
            r_lead = p.add_run()
            r_lead.text = lead_match.group(1) + (" " if lead_match.group(1).endswith(":") else "")
            _apply_font(r_lead, fonts, size_pt=font_size, color=theme.primary, bold=True)

            r_body = p.add_run()
            r_body.text = lead_match.group(2)
            _apply_font(r_body, fonts, size_pt=font_size, color=theme.ink, bold=False)
        else:
            r_txt = p.add_run()
            r_txt.text = text
            _apply_font(r_txt, fonts, size_pt=font_size, color=theme.ink, bold=False)


def _set_cell_borders(
    cell,
    *,
    top_hex: str | None = None,
    top_pt: float = 0.75,
    bottom_hex: str | None = None,
    bottom_pt: float = 0.75,
) -> None:
    """Apply clean publication-style Booktabs horizontal rules (no vertical borders)."""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tcPr.find(qn(tag))
        if old is not None:
            tcPr.remove(old)

    def _add_ln(tag: str, color_hex: str | None, width_pt: float) -> None:
        ln = OxmlElement(tag)
        if color_hex is None:
            ln.append(OxmlElement("a:noFill"))
        else:
            ln.set("w", str(int(width_pt * 12700)))
            ln.set("cap", "flat")
            ln.set("cmpd", "sng")
            sf = OxmlElement("a:solidFill")
            srgb = OxmlElement("a:srgbClr")
            srgb.set("val", color_hex)
            sf.append(srgb)
            ln.append(sf)
        tcPr.append(ln)

    _add_ln("a:lnL", None, 0)
    _add_ln("a:lnR", None, 0)
    _add_ln("a:lnT", top_hex, top_pt)
    _add_ln("a:lnB", bottom_hex, bottom_pt)


def _rgb_hex(c: RGBColor) -> str:
    return f"{c[0]:02X}{c[1]:02X}{c[2]:02X}"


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


def _nav_label_for_slide(spec: SlideSpec, lang: str) -> str:
    """Map each content slide to a concise, university-style top navigation tab label."""
    zh = lang == "zh"
    sec_low = (spec.section or "").lower()
    if spec.layout == "overview":
        return "工作总览" if zh else "Overview"
    if spec.layout == "metrics_table" and ("code" in sec_low or "diff" in sec_low or "代码" in sec_low):
        return "代码改动" if zh else "Code Diff"
    if spec.layout == "literature_grid":
        return "文献综述" if zh else "Literature"
    if spec.layout in {"experiment_figure", "metrics_table"}:
        return "实验进展" if zh else "Experiments"
    if spec.layout == "failure_retro":
        return "问题复盘" if zh else "Failures"
    if spec.layout == "next_steps":
        return "下周计划" if zh else "Next Plan"
    # Fallback: strip numeric prefixes from custom section text
    cleaned = re.sub(r"^\d+[a-z]?\s*[·.\-]\s*", "", spec.section or "").strip()
    return cleaned[:10] if cleaned else ("进展汇报" if zh else "Progress")


def _extract_nav_tabs(deck: DeckSpec) -> list[str]:
    tabs: list[str] = []
    for s in deck.slides:
        if s.layout in {"cover", "closing"}:
            continue
        lbl = _nav_label_for_slide(s, deck.lang)
        if lbl not in tabs:
            tabs.append(lbl)
    return tabs[:6]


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
    headers = ["实验名称", "环境", "状态", *top_keys] if zh else ["Experiment", "Target", "Status", *top_keys]
    rows = []
    for e in metric_exps[:6]:
        vals = [
            f"{e.metrics[k]:.4g}" if isinstance(e.metrics.get(k), float) else str(e.metrics.get(k, "-"))[:22]
            for k in top_keys
        ]
        rows.append([e.title[:32], e.execution_target[:16], e.status, *vals])
    return headers, rows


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


def _add_top_nav_chrome(
    slide,
    spec: SlideSpec,
    *,
    deck: DeckSpec,
    nav_tabs: list[str],
    slide_num: int,
    total_slides: int,
    fonts: tuple[str, str],
    theme: PPTTheme,
    bundle: WeeklyEvidenceBundle,
    repo: Repository | None,
    is_failure: bool = False,
    logo_path: Path | None = None,
) -> None:
    """Render university-style top navigation bar + clean ▶ slide title + verified DOI footer."""
    _set_bg(slide, theme.canvas)

    # 1. Full-width solid academic top navigation bar
    _add_rect(slide, 0.0, 0.0, SLIDE_W_IN, NAV_H_IN, fill=theme.primary)
    _add_rect(slide, 0.0, NAV_H_IN, SLIDE_W_IN, 0.024, fill=theme.nav_shadow)

    # Optional user-supplied lab/institution logo inside crisp white pill on far left of nav bar
    brand_left = 0.45
    if logo_path is not None and logo_path.is_file():
        _add_rect(slide, 0.24, 0.08, 0.46, 0.46, fill=theme.white, rounded=False)
        _add_contained_picture(slide, logo_path, 0.27, 0.11, 0.40, 0.40)
        brand_left = 0.84

    # Subtle left identifier on nav bar (lab name or project name — never tool branding)
    brand_text = (deck.lab_name or bundle.project_name or "").strip()[:28]
    if brand_text:
        _add_textbox(
            slide,
            brand_left,
            0.12,
            max(2.6, 4.55 - brand_left),
            0.38,
            brand_text,
            fonts=fonts,
            font_size=11.5,
            color=theme.white,
            bold=True,
            valign=MSO_ANCHOR.MIDDLE,
        )

    # Right-aligned section navigation tabs with active pure-white highlight card
    active_label = _nav_label_for_slide(spec, deck.lang)
    if nav_tabs:
        n_tabs = len(nav_tabs)
        max_region_w = 8.40
        tab_w = min(1.75, max_region_w / n_tabs)
        start_x = SLIDE_W_IN - 0.25 - tab_w * n_tabs
        for t_idx, label in enumerate(nav_tabs):
            tx = start_x + t_idx * tab_w
            is_active = label == active_label
            if is_active:
                _add_rect(slide, tx, 0.0, tab_w, NAV_H_IN, fill=theme.white)
                if is_failure:
                    _add_rect(slide, tx, NAV_H_IN - 0.055, tab_w, 0.055, fill=theme.danger)
                tab_color = theme.danger if is_failure else theme.primary
                _add_textbox(
                    slide,
                    tx + 0.03,
                    0.06,
                    tab_w - 0.06,
                    NAV_H_IN - 0.12,
                    label,
                    fonts=fonts,
                    font_size=11.5,
                    color=tab_color,
                    bold=True,
                    align=PP_ALIGN.CENTER,
                    valign=MSO_ANCHOR.MIDDLE,
                )
            else:
                _add_textbox(
                    slide,
                    tx + 0.03,
                    0.06,
                    tab_w - 0.06,
                    NAV_H_IN - 0.12,
                    label,
                    fonts=fonts,
                    font_size=11.0,
                    color=theme.nav_inactive,
                    bold=False,
                    align=PP_ALIGN.CENTER,
                    valign=MSO_ANCHOR.MIDDLE,
                )

    # 2. Academic ▶ Slide Title + optional Subtitle
    accent_color = theme.danger if is_failure else theme.primary
    tb_title = slide.shapes.add_textbox(Inches(0.65), Inches(0.76), Inches(12.03), Inches(0.46))
    tf_title = tb_title.text_frame
    tf_title.word_wrap = True
    tf_title.margin_left = tf_title.margin_right = tf_title.margin_top = tf_title.margin_bottom = Inches(0.02)
    p_title = tf_title.paragraphs[0]
    r_tri = p_title.add_run()
    r_tri.text = "▶  "
    _apply_font(r_tri, fonts, size_pt=16, color=accent_color, bold=True)
    r_t = p_title.add_run()
    r_t.text = spec.title[:78]
    _apply_font(r_t, fonts, size_pt=22, color=accent_color, bold=True)

    if spec.subtitle:
        _add_textbox(
            slide,
            0.98,
            1.21,
            11.70,
            0.28,
            spec.subtitle[:115],
            fonts=fonts,
            font_size=11.0,
            color=theme.slate,
        )

    # 3. Clean Bottom Footer + Verified DOI Citation Footnote + Slide Number
    _add_rect(slide, 0.65, 6.92, 12.03, 0.012, fill=theme.border)
    footnote = _resolve_footnotes(spec.paper_ids, bundle, repo)
    if footnote:
        _add_textbox(
            slide,
            0.65,
            6.96,
            11.10,
            0.46,
            footnote[:240],
            fonts=fonts,
            font_size=9.5,
            color=theme.muted,
        )
    else:
        _add_textbox(
            slide,
            0.65,
            6.99,
            10.80,
            0.34,
            f"{bundle.project_name}  ·  {bundle.date_range_label}",
            fonts=fonts,
            font_size=9.5,
            color=theme.muted,
        )
    _add_textbox(
        slide,
        11.80,
        6.99,
        0.88,
        0.34,
        f"{slide_num} / {total_slides}",
        fonts=fonts,
        font_size=11.0,
        color=accent_color,
        bold=True,
        align=PP_ALIGN.RIGHT,
    )


def _render_cover(
    slide,
    deck: DeckSpec,
    spec: SlideSpec,
    bundle: WeeklyEvidenceBundle,
    fonts: tuple[str, str],
    theme: PPTTheme,
    logo_path: Path | None = None,
) -> None:
    """Signature university white-band-white academic cover inspired by top lab templates."""
    _set_bg(slide, theme.canvas)
    zh = deck.lang == "zh"

    # Top white band: optional user logo + lab header & right date label
    top_label = deck.lab_name or ("学术组会汇报" if zh else "ACADEMIC RESEARCH GROUP")
    if logo_path is not None and logo_path.is_file():
        max_lw, max_lh = 1.90, 0.82
        with Image.open(logo_path) as im:
            iw, ih = im.size
        if iw > 0 and ih > 0:
            scale = min(max_lw / iw, max_lh / ih)
            disp_w, disp_h = iw * scale, ih * scale
            logo_y = 0.38 + (max_lh - disp_h) / 2.0
            slide.shapes.add_picture(str(logo_path), Inches(0.65), Inches(logo_y), Inches(disp_w), Inches(disp_h))
            bar_x = 0.65 + disp_w + 0.22
        else:
            bar_x = 0.65
        _add_rect(slide, bar_x, 0.56, 0.06, 0.44, fill=theme.primary)
        _add_textbox(
            slide,
            bar_x + 0.18,
            0.54,
            max(3.5, 8.40 - bar_x),
            0.48,
            top_label[:44],
            fonts=fonts,
            font_size=16,
            color=theme.primary,
            bold=True,
            valign=MSO_ANCHOR.MIDDLE,
        )
    else:
        _add_rect(slide, 0.65, 0.56, 0.08, 0.44, fill=theme.primary)
        _add_textbox(
            slide,
            0.84,
            0.54,
            7.50,
            0.48,
            top_label[:48],
            fonts=fonts,
            font_size=16,
            color=theme.primary,
            bold=True,
            valign=MSO_ANCHOR.MIDDLE,
        )
    if deck.date_range:
        _add_textbox(
            slide,
            8.60,
            0.58,
            4.08,
            0.40,
            deck.date_range,
            fonts=fonts,
            font_size=12,
            color=theme.slate,
            align=PP_ALIGN.RIGHT,
            valign=MSO_ANCHOR.MIDDLE,
        )

    # Signature double-ruled deep academic center banner
    _add_rect(slide, 0.0, 1.66, SLIDE_W_IN, 0.04, fill=theme.primary)
    _add_rect(slide, 0.0, 1.78, SLIDE_W_IN, 2.74, fill=theme.primary)
    _add_rect(slide, 0.0, 4.60, SLIDE_W_IN, 0.04, fill=theme.primary)

    # Subtle section tag inside top-left of banner
    tag_text = "工作汇报" if zh else "WEEKLY GROUP MEETING"
    _add_textbox(
        slide,
        0.65,
        1.94,
        5.0,
        0.38,
        tag_text,
        fonts=fonts,
        font_size=13,
        color=theme.nav_inactive,
        bold=True,
    )

    # Centered authoritative white title + subtitle
    _add_textbox(
        slide,
        0.80,
        2.42,
        11.73,
        1.15,
        spec.title[:86],
        fonts=fonts,
        font_size=34,
        color=theme.white,
        bold=True,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    sub = spec.subtitle or deck.date_range
    if sub:
        _add_textbox(
            slide,
            0.80,
            3.62,
            11.73,
            0.55,
            sub[:100],
            fonts=fonts,
            font_size=16,
            color=theme.banner_sub,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
        )

    # Bottom white area: crisp presenter / lab / date metadata
    meta_parts: list[str] = []
    if deck.author:
        meta_parts.append(f"{'汇报人：' if zh else 'Presenter: '}{deck.author}")
    if deck.lab_name:
        meta_parts.append(f"{'课题组：' if zh else 'Group: '}{deck.lab_name}")
    if deck.date_range and deck.date_range not in (sub or ""):
        meta_parts.append(f"{'日期：' if zh else 'Date: '}{deck.date_range}")
    if meta_parts:
        _add_textbox(
            slide,
            0.80,
            4.86,
            11.73,
            0.40,
            "      |      ".join(meta_parts),
            fonts=fonts,
            font_size=13.5,
            color=theme.ink,
            bold=True,
            align=PP_ALIGN.CENTER,
        )

    # Crisp bottom KPI summary cards (white card + bottom primary bar)
    kpis = (spec.kpis or _default_kpis(bundle, deck.lang))[:4]
    if kpis:
        total_w = 12.03
        gap = 0.25
        n = len(kpis)
        card_w = (total_w - gap * (n - 1)) / n
        start_x = 0.65
        y = 5.56
        card_h = 1.24
        for idx, card in enumerate(kpis):
            x = start_x + idx * (card_w + gap)
            _add_rect(slide, x, y, card_w, card_h, fill=theme.card_bg, line=theme.border)
            _add_rect(slide, x, y + card_h - 0.055, card_w, 0.055, fill=theme.primary)
            _add_textbox(
                slide,
                x + 0.18,
                y + 0.14,
                card_w - 0.36,
                0.56,
                card.value,
                fonts=fonts,
                font_size=26,
                color=theme.primary,
                bold=True,
                align=PP_ALIGN.CENTER,
            )
            _add_textbox(
                slide,
                x + 0.18,
                y + 0.74,
                card_w - 0.36,
                0.34,
                card.label,
                fonts=fonts,
                font_size=11.5,
                color=theme.slate,
                align=PP_ALIGN.CENTER,
            )


def _render_closing(
    slide,
    deck: DeckSpec,
    spec: SlideSpec,
    fonts: tuple[str, str],
    theme: PPTTheme,
) -> None:
    """Clean academic Thank-You / Q&A closing slide modeled on top university templates."""
    _set_bg(slide, theme.canvas)
    zh = deck.lang == "zh"

    # Upper half solid academic primary backdrop
    _add_rect(slide, 0.0, 0.0, SLIDE_W_IN, 3.65, fill=theme.primary)

    # Optional lab header centered in top blue area
    if deck.lab_name:
        _add_textbox(
            slide,
            0.80,
            0.55,
            11.73,
            0.45,
            deck.lab_name[:60],
            fonts=fonts,
            font_size=15,
            color=theme.banner_sub,
            bold=True,
            align=PP_ALIGN.CENTER,
        )

    # Centered crisp floating white card bridging blue & white halves
    card_x, card_y, card_w, card_h = 1.25, 1.48, 10.83, 4.65
    _add_rect(slide, card_x, card_y, card_w, card_h, fill=theme.white, line=theme.border, line_pt=1.0)
    _add_rect(slide, card_x, card_y + card_h - 0.07, card_w, 0.07, fill=theme.primary)

    title_text = spec.title or ("敬请各位老师批评指正" if zh else "Thank You for Listening")
    sub_text = spec.subtitle or (
        "Thanks for your attention · Q & A" if zh else "Questions & Advisor Feedback Welcome"
    )
    _add_textbox(
        slide,
        card_x + 0.50,
        card_y + 0.92,
        card_w - 1.00,
        1.00,
        title_text[:60],
        fonts=fonts,
        font_size=34,
        color=theme.primary,
        bold=True,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _add_textbox(
        slide,
        card_x + 0.50,
        card_y + 2.02,
        card_w - 1.00,
        0.55,
        sub_text[:80],
        fonts=fonts,
        font_size=17,
        color=theme.secondary,
        bold=True,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Subtle divider inside card
    _add_rect(slide, card_x + 3.40, card_y + 2.86, card_w - 6.80, 0.018, fill=theme.border)

    meta_parts: list[str] = []
    if deck.author:
        meta_parts.append(f"{'汇报人：' if zh else 'Presenter: '}{deck.author}")
    if deck.lab_name:
        meta_parts.append(f"{'课题组：' if zh else 'Lab: '}{deck.lab_name}")
    if deck.date_range:
        meta_parts.append(deck.date_range)
    if meta_parts:
        _add_textbox(
            slide,
            card_x + 0.60,
            card_y + 3.22,
            card_w - 1.20,
            0.50,
            "      |      ".join(meta_parts),
            fonts=fonts,
            font_size=13.5,
            color=theme.slate,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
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
    fonts: tuple[str, str],
    theme: PPTTheme,
    header_fill: RGBColor,
    alt_row_fill: RGBColor,
) -> None:
    """Render a clean Booktabs-style publication academic table (horizontal rules only)."""
    if not headers:
        return
    visible_rows = rows[:6]
    n_rows = 1 + len(visible_rows)
    n_cols = len(headers)
    header_h = 0.54
    body_h = min(0.95, max(0.56, (height - header_h) / max(1, len(visible_rows))))
    actual_h = header_h + body_h * len(visible_rows)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(actual_h))
    table = shape.table
    table.rows[0].height = Inches(header_h)
    for r_i in range(1, n_rows):
        table.rows[r_i].height = Inches(body_h)

    # Smart proportional column widths based on content length
    col_weights: list[float] = []
    for c_idx in range(n_cols):
        max_len = len(str(headers[c_idx]))
        for row in visible_rows:
            if c_idx < len(row):
                max_len = max(max_len, len(str(row[c_idx])))
        col_weights.append(min(44.0, max(16.0, float(max_len))))
    total_weight = sum(col_weights) or float(n_cols)
    for c_idx, wt in enumerate(col_weights):
        table.columns[c_idx].width = Inches(width * (wt / total_weight))

    header_hex = _rgb_hex(header_fill)
    border_hex = _rgb_hex(theme.border)

    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.11)
        cell.margin_right = Inches(0.11)
        cell.margin_top = Inches(0.06)
        cell.margin_bottom = Inches(0.06)
        _set_cell_borders(cell, top_hex=header_hex, top_pt=1.5, bottom_hex=header_hex, bottom_pt=1.25)
        p = cell.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = str(h_text)[:36]
        _apply_font(r, fonts, size_pt=12.5, color=theme.white, bold=True)

    for r_idx, row in enumerate(visible_rows, start=1):
        bg = theme.white if r_idx % 2 == 1 else alt_row_fill
        is_last = r_idx == len(visible_rows)
        for c_idx in range(n_cols):
            val = str(row[c_idx]) if c_idx < len(row) else "-"
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.11)
            cell.margin_right = Inches(0.11)
            cell.margin_top = Inches(0.06)
            cell.margin_bottom = Inches(0.06)
            _set_cell_borders(
                cell,
                top_hex=None,
                bottom_hex=header_hex if is_last else border_hex,
                bottom_pt=1.5 if is_last else 0.5,
            )
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = val[:115]
            _apply_font(r, fonts, size_pt=11.5, color=theme.ink, bold=(c_idx == 0))


def _split_next_steps(bullets: list[str]) -> tuple[list[str], list[str]]:
    """Split next-steps items into Near-Term Plan (left) and Discussion/Milestones (right)."""
    plan_items: list[str] = []
    discuss_items: list[str] = []
    discuss_keywords = (
        "待讨论",
        "组会讨论",
        "讨论点",
        "请教",
        "对齐",
        "长期",
        "?",
        "？",
        "discuss",
        "advisor",
        "milestone",
        "question",
    )
    for b in bullets:
        low = b.lower()
        if any(kw in low for kw in discuss_keywords):
            discuss_items.append(b)
        else:
            plan_items.append(b)
    if not discuss_items and len(plan_items) >= 2:
        mid = (len(plan_items) + 1) // 2
        return plan_items[:mid], plan_items[mid:]
    if not plan_items and len(discuss_items) >= 2:
        mid = (len(discuss_items) + 1) // 2
        return discuss_items[:mid], discuss_items[mid:]
    return plan_items, discuss_items


def render_deck_to_pptx(
    deck: DeckSpec,
    bundle: WeeklyEvidenceBundle,
    repo: Repository | None,
    output_path: Path,
    *,
    template_path: Path | None = None,
    theme: str = DEFAULT_THEME,
    logo_path: Path | None = None,
) -> Path:
    """Render a validated DeckSpec into a polished 16:9 university academic .pptx file."""
    if template_path and template_path.is_file():
        prs = Presentation(str(template_path))
    else:
        prs = Presentation()
        prs.slide_width = Inches(SLIDE_W_IN)
        prs.slide_height = Inches(SLIDE_H_IN)

    blank_layout = prs.slide_layouts[6] if len(prs.slide_layouts) > 6 else prs.slide_layouts[-1]
    fonts = _font_for_lang(deck.lang)
    pal = resolve_theme(theme)
    fig_map = bundle.figure_map()
    nav_tabs = _extract_nav_tabs(deck)
    total = len(deck.slides)
    zh = deck.lang == "zh"
    valid_logo = logo_path if (logo_path is not None and logo_path.is_file()) else None

    for idx, spec in enumerate(deck.slides, start=1):
        slide = prs.slides.add_slide(blank_layout)

        if spec.layout == "cover":
            _render_cover(slide, deck, spec, bundle, fonts, pal, logo_path=valid_logo)

        elif spec.layout == "closing":
            _render_closing(slide, deck, spec, fonts, pal)

        elif spec.layout == "overview":
            _add_top_nav_chrome(
                slide,
                spec,
                deck=deck,
                nav_tabs=nav_tabs,
                slide_num=idx,
                total_slides=total,
                fonts=fonts,
                theme=pal,
                bundle=bundle,
                repo=repo,
                logo_path=valid_logo,
            )
            # Symmetric full-width KPI row at top=1.55 (right edge=12.68) with clean bottom accent bar
            kpis = (spec.kpis or _default_kpis(bundle, deck.lang))[:4]
            total_w = 12.03
            gap = 0.25
            n = max(1, len(kpis))
            card_w = (total_w - gap * (n - 1)) / n
            kpi_h = 1.15
            for k_i, kpi in enumerate(kpis):
                x = 0.65 + k_i * (card_w + gap)
                _add_rect(slide, x, 1.55, card_w, kpi_h, fill=pal.card_bg, line=pal.border)
                _add_rect(slide, x, 1.55 + kpi_h - 0.055, card_w, 0.055, fill=pal.primary)
                _add_textbox(
                    slide,
                    x + 0.18,
                    1.64,
                    card_w - 0.36,
                    0.50,
                    kpi.value,
                    fonts=fonts,
                    font_size=26,
                    color=pal.primary,
                    bold=True,
                )
                _add_textbox(
                    slide,
                    x + 0.18,
                    2.20,
                    card_w - 0.36,
                    0.34,
                    kpi.label,
                    fonts=fonts,
                    font_size=11.5,
                    color=pal.slate,
                )

            # Spacious academic takeaways surface with crisp left accent bar (16.5 pt body)
            _add_rect(slide, 0.65, 2.94, 12.03, 3.74, fill=pal.soft_tint, line=pal.border)
            _add_rect(slide, 0.65, 2.94, 0.08, 3.74, fill=pal.primary)
            _add_bullets_box(
                slide,
                0.96,
                3.18,
                11.48,
                3.32,
                spec.bullets,
                fonts=fonts,
                theme=pal,
                font_size=16.5,
                space_after_pt=13.0,
            )

        elif spec.layout == "literature_grid":
            _add_top_nav_chrome(
                slide,
                spec,
                deck=deck,
                nav_tabs=nav_tabs,
                slide_num=idx,
                total_slides=total,
                fonts=fonts,
                theme=pal,
                bundle=bundle,
                repo=repo,
                logo_path=valid_logo,
            )
            items = spec.bullets[:3]
            card_h = 1.54
            gap = 0.18
            for b_i, text in enumerate(items):
                y = 1.58 + b_i * (card_h + gap)
                _add_rect(slide, 0.65, y, 12.03, card_h, fill=pal.card_bg, line=pal.border)
                _add_rect(slide, 0.65, y, 0.08, card_h, fill=pal.primary)
                # Numbered academic badge (01 / 02 / 03)
                _add_rect(slide, 0.90, y + 0.24, 0.52, 0.52, fill=pal.primary)
                _add_textbox(
                    slide,
                    0.90,
                    y + 0.24,
                    0.52,
                    0.52,
                    f"0{b_i + 1}",
                    fonts=fonts,
                    font_size=15,
                    color=pal.white,
                    bold=True,
                    align=PP_ALIGN.CENTER,
                    valign=MSO_ANCHOR.MIDDLE,
                )
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                if len(lines) >= 2:
                    box = slide.shapes.add_textbox(
                        Inches(1.60), Inches(y + 0.18), Inches(10.88), Inches(card_h - 0.28)
                    )
                    tf = box.text_frame
                    tf.word_wrap = True
                    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)
                    p1 = tf.paragraphs[0]
                    p1.space_after = Pt(6)
                    r1 = p1.add_run()
                    r1.text = lines[0][:110]
                    _apply_font(r1, fonts, size_pt=14.5, color=pal.primary, bold=True)

                    p2 = tf.add_paragraph()
                    p2.line_spacing = 1.2
                    r2 = p2.add_run()
                    r2.text = " ".join(lines[1:])[:135]
                    _apply_font(r2, fonts, size_pt=13.0, color=pal.ink, bold=False)
                else:
                    _add_textbox(
                        slide,
                        1.60,
                        y + 0.22,
                        10.88,
                        card_h - 0.34,
                        text[:200],
                        fonts=fonts,
                        font_size=14.5,
                        color=pal.ink,
                        line_spacing=1.22,
                    )

        elif spec.layout == "experiment_figure":
            _add_top_nav_chrome(
                slide,
                spec,
                deck=deck,
                nav_tabs=nav_tabs,
                slide_num=idx,
                total_slides=total,
                fonts=fonts,
                theme=pal,
                bundle=bundle,
                repo=repo,
                logo_path=valid_logo,
            )
            # Wide figure stage on left (7.35 in wide for crisp chart legibility)
            _add_rect(slide, 0.65, 1.56, 7.35, 4.24, fill=pal.card_bg, line=pal.border)
            fig = fig_map.get(spec.artifact_id or "")
            if fig and Path(fig.abs_path).is_file():
                _add_contained_picture(slide, Path(fig.abs_path), 0.76, 1.66, 7.13, 4.04)
            else:
                _add_textbox(
                    slide,
                    1.0,
                    3.40,
                    6.6,
                    0.50,
                    "[Figure unavailable on disk]",
                    fonts=fonts,
                    font_size=14,
                    color=pal.muted,
                    align=PP_ALIGN.CENTER,
                )

            # Right structured observations card (soft academic tint + top primary accent rule)
            _add_rect(slide, 8.20, 1.56, 4.48, 4.24, fill=pal.soft_tint, line=pal.border)
            _add_rect(slide, 8.20, 1.56, 4.48, 0.055, fill=pal.primary)
            _add_bullets_box(
                slide,
                8.38,
                1.76,
                4.12,
                3.90,
                spec.bullets,
                fonts=fonts,
                theme=pal,
                font_size=13.5,
                space_after_pt=9.0,
                max_items=5,
            )

            # Signature full-width bottom Key Takeaway Banner (advisor-friendly 1-line conclusion)
            banner_text = (spec.takeaway or "").strip()
            if not banner_text:
                if spec.figure_caption:
                    banner_text = spec.figure_caption
                elif spec.bullets:
                    banner_text = spec.bullets[-1]
            prefix = "核心结论：" if zh else "Key Takeaway: "
            full_banner = (prefix + banner_text)[:120] if banner_text else (spec.figure_caption or spec.title)[:120]
            _add_rect(slide, 0.65, 5.98, 12.03, 0.76, fill=pal.primary)
            _add_textbox(
                slide,
                0.92,
                6.02,
                11.49,
                0.68,
                full_banner,
                fonts=fonts,
                font_size=13.5,
                color=pal.white,
                bold=True,
                align=PP_ALIGN.CENTER,
                valign=MSO_ANCHOR.MIDDLE,
            )

        elif spec.layout == "metrics_table":
            _add_top_nav_chrome(
                slide,
                spec,
                deck=deck,
                nav_tabs=nav_tabs,
                slide_num=idx,
                total_slides=total,
                fonts=fonts,
                theme=pal,
                bundle=bundle,
                repo=repo,
                logo_path=valid_logo,
            )
            headers, rows = spec.table_headers, spec.table_rows
            if not headers or not rows:
                headers, rows = _fallback_metrics_table(bundle, deck.lang)
            if headers and rows:
                _render_table(
                    slide,
                    headers,
                    rows,
                    left=0.65,
                    top=1.62,
                    width=12.03,
                    height=5.00,
                    fonts=fonts,
                    theme=pal,
                    header_fill=pal.primary,
                    alt_row_fill=pal.soft_tint,
                )
            elif spec.bullets:
                _add_rect(slide, 0.65, 1.62, 12.03, 5.00, fill=pal.soft_tint, line=pal.border)
                _add_bullets_box(
                    slide, 0.96, 1.90, 11.40, 4.45, spec.bullets, fonts=fonts, theme=pal, font_size=16.0
                )

        elif spec.layout == "failure_retro":
            _add_top_nav_chrome(
                slide,
                spec,
                deck=deck,
                nav_tabs=nav_tabs,
                slide_num=idx,
                total_slides=total,
                fonts=fonts,
                theme=pal,
                bundle=bundle,
                repo=repo,
                is_failure=True,
                logo_path=valid_logo,
            )
            if spec.table_headers and spec.table_rows:
                _render_table(
                    slide,
                    spec.table_headers,
                    spec.table_rows,
                    left=0.65,
                    top=1.62,
                    width=12.03,
                    height=5.00,
                    fonts=fonts,
                    theme=pal,
                    header_fill=pal.danger,
                    alt_row_fill=pal.danger_tint,
                )
            elif spec.bullets:
                items = spec.bullets[:4]
                card_h = 1.12
                gap = 0.16
                for b_i, text in enumerate(items):
                    y = 1.60 + b_i * (card_h + gap)
                    _add_rect(slide, 0.65, y, 12.03, card_h, fill=pal.card_bg, line=pal.border)
                    _add_rect(slide, 0.65, y, 0.09, card_h, fill=pal.danger)
                    _add_textbox(
                        slide,
                        0.92,
                        y + 0.16,
                        11.55,
                        card_h - 0.24,
                        text[:240],
                        fonts=fonts,
                        font_size=13.5,
                        color=pal.ink,
                    )
            elif bundle.failures:
                f_headers = (
                    ["类型", "失败现象", "根因分析", "改进/教训"]
                    if zh
                    else ["Category", "Failure", "Root Cause", "Lesson"]
                )
                f_rows = [
                    [f.category, f.summary[:72], (f.root_cause or "-")[:72], (f.lesson_learned or "-")[:72]]
                    for f in bundle.failures[:5]
                ]
                _render_table(
                    slide,
                    f_headers,
                    f_rows,
                    left=0.65,
                    top=1.62,
                    width=12.03,
                    height=5.00,
                    fonts=fonts,
                    theme=pal,
                    header_fill=pal.danger,
                    alt_row_fill=pal.danger_tint,
                )

        else:  # next_steps — dual-card academic checklist with rounded pill headers
            _add_top_nav_chrome(
                slide,
                spec,
                deck=deck,
                nav_tabs=nav_tabs,
                slide_num=idx,
                total_slides=total,
                fonts=fonts,
                theme=pal,
                bundle=bundle,
                repo=repo,
                logo_path=valid_logo,
            )
            left_items, right_items = _split_next_steps(spec.bullets)
            if left_items and right_items:
                cards = [
                    (0.65, pal.secondary, "近期推进计划" if zh else "Near-Term Action Plan", left_items),
                    (6.86, pal.primary, "组会待讨论 / 下步重点" if zh else "Discussion & Milestones", right_items),
                ]
                for cx, pill_color, heading, items in cards:
                    cw, ch = 5.82, 5.05
                    cy = 1.62
                    _add_rect(slide, cx, cy, cw, ch, fill=pal.card_bg, line=pal.border)
                    _add_rect(slide, cx, cy + ch - 0.055, cw, 0.055, fill=pill_color)
                    # Rounded pill header
                    pill_w = 4.30
                    pill_x = cx + (cw - pill_w) / 2.0
                    _add_rect(slide, pill_x, cy + 0.28, pill_w, 0.56, fill=pill_color, rounded=True)
                    _add_textbox(
                        slide,
                        pill_x + 0.12,
                        cy + 0.30,
                        pill_w - 0.24,
                        0.52,
                        heading,
                        fonts=fonts,
                        font_size=15,
                        color=pal.white,
                        bold=True,
                        align=PP_ALIGN.CENTER,
                        valign=MSO_ANCHOR.MIDDLE,
                    )
                    _add_bullets_box(
                        slide,
                        cx + 0.34,
                        cy + 1.08,
                        cw - 0.68,
                        ch - 1.32,
                        items,
                        fonts=fonts,
                        theme=pal,
                        font_size=15.0,
                        marker="☐  ",
                        marker_color=pill_color,
                        space_after_pt=14.0,
                        max_items=5,
                    )
            else:
                _add_rect(slide, 0.65, 1.62, 12.03, 5.05, fill=pal.card_bg, line=pal.border)
                _add_rect(slide, 0.65, 6.615, 12.03, 0.055, fill=pal.primary)
                _add_bullets_box(
                    slide,
                    1.00,
                    1.98,
                    11.33,
                    4.40,
                    spec.bullets,
                    fonts=fonts,
                    theme=pal,
                    font_size=16.5,
                    marker="☐  ",
                    marker_color=pal.primary,
                    space_after_pt=14.0,
                )

        # Attach full provenance Speaker Notes
        if spec.speaker_notes:
            notes_slide = slide.notes_slide
            notes_slide.notes_text_frame.text = spec.speaker_notes

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    return output_path
