"""Phase 4 tests: 7-day SQLite aggregation, DeckSpec Citation/Asset Guard, and academic .pptx rendering."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Inches

from labclaw.config import WorkspacePaths, load_config
from labclaw.db import Repository
from labclaw.llm import LLMResponse, TokenUsage
from labclaw.ppt import (
    aggregate_weekly_evidence,
    plan_deck_spec,
    render_deck_to_pptx,
)


def _seed_weekly_workspace(repo: Repository, workspace: WorkspacePaths) -> tuple[str, str]:
    run = repo.create_run(goal="Weekly sparse attention study", target_phases=["literature", "experiment"])
    repo.upsert_paper(
        {
            "paper_id": "vaswani2017_attention",
            "title": "Attention Is All You Need",
            "authors": ["Ashish Vaswani", "Noam Shazeer"],
            "year": 2017,
            "doi": "10.48550/arXiv.1706.03762",
            "arxiv_id": "1706.03762",
            "abstract": "We propose the Transformer achieving 28.4 BLEU on WMT14 En-De.",
            "source": "both",
            "verification_status": "verified_doi",
            "verification_source": "crossref",
            "full_text_source": "html",
        }
    )
    repo.add_citation_claim(
        paper_id="vaswani2017_attention",
        run_id=run["run_id"],
        claim_text="Transformer reaches 28.4 BLEU on WMT14 En-De.",
        evidence_snippet="achieving 28.4 BLEU on WMT14 En-De",
        section="Abstract",
        source_tier="abstract",
        snippet_verified=True,
    )
    # Also insert an UNVERIFIED paper to prove it never leaks into the PPTX!
    repo.upsert_paper(
        {
            "paper_id": "fake2026_hallucination",
            "title": "Nonexistent Paper",
            "authors": ["Nobody"],
            "year": 2026,
            "doi": "10.9999/fake",
            "source": "openalex",
            "verification_status": "unverified",
        }
    )

    exp = repo.create_experiment(
        run_id=run["run_id"],
        title="KV Sparsity Sweep",
        hypothesis="0.5 retention keeps >90% accuracy",
        execution_target="ssh:lab-gpu",
        command="python3 script.py",
        workdir="experiments/exp_demo",
    )
    repo.update_experiment(
        exp["exp_id"],
        status="completed",
        exit_code=0,
        metrics={"accuracy": 0.915, "speedup": 2.4},
        summary="0.5 retention yields best Pareto trade-off.",
        finished=True,
    )

    fig_dir = workspace.experiments_dir / "exp_demo" / "artifacts"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "pareto_curve.png"
    Image.new("RGB", (800, 480), (43, 108, 176)).save(fig_path)
    art = repo.add_artifact(
        run_id=run["run_id"],
        exp_id=exp["exp_id"],
        kind="figure",
        path=str(fig_path.relative_to(workspace.root)),
        caption="Pareto frontier of KV retention ratio vs accuracy",
    )

    repo.add_failure(
        run_id=run["run_id"],
        exp_id=exp["exp_id"],
        category="oom",
        summary="Batch size 64 OOMed on 24GB GPU",
        root_cause="Uncompressed KV cache exceeded VRAM during 32k context prefill.",
        lesson_learned="Enable gradient checkpointing and cap prefill chunk size to 4096.",
    )
    return run["run_id"], art["artifact_id"]


def test_deterministic_no_llm_pptx_renders_verified_citations_figures_and_failures(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    _seed_weekly_workspace(repo, workspace)
    cfg = load_config(workspace.root)
    bundle = aggregate_weekly_evidence(repo, workspace, cfg, days=7)

    assert len(bundle.papers) == 1  # unverified paper excluded!
    assert len(bundle.figures) == 1
    assert len(bundle.failures) == 1

    deck, warnings = plan_deck_spec(bundle, repo, use_llm=False, lang="zh")
    assert warnings == []
    out_pptx = workspace.reports_dir / "weekly_meeting.pptx"
    render_deck_to_pptx(deck, bundle, repo, out_pptx)
    assert out_pptx.is_file()

    # Inspect generated .pptx structurally with python-pptx
    prs = Presentation(str(out_pptx))
    assert len(prs.slides) >= 6  # cover, overview, lit, figure, metrics, failure_retro, next_steps

    all_text_chunks: list[str] = []
    picture_count = 0
    max_w = Inches(13.333)
    max_h = Inches(7.5)

    for slide in prs.slides:
        for shape in slide.shapes:
            # Verify every shape fits cleanly inside 16:9 canvas bounds (no overflow!)
            assert shape.left >= 0
            assert shape.top >= 0
            assert shape.left + shape.width <= max_w + Inches(0.05)
            assert shape.top + shape.height <= max_h + Inches(0.05)
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                picture_count += 1
            if shape.has_text_frame:
                all_text_chunks.append(shape.text_frame.text)
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        all_text_chunks.append(cell.text)

    combined = "\n".join(all_text_chunks)
    assert picture_count == 1
    assert "10.48550/arXiv.1706.03762" in combined  # verified DOI footnote rendered!
    assert "10.9999/fake" not in combined  # unverified DOI excluded!
    assert "Batch size 64 OOMed" in combined  # failure retrospective present!
    assert prs.slides[0].notes_slide.notes_text_frame.text.strip() != ""


def test_llm_deck_planner_guards_against_hallucinated_paper_and_artifact_ids(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    _, valid_art_id = _seed_weekly_workspace(repo, workspace)
    cfg = load_config(workspace.root)
    bundle = aggregate_weekly_evidence(repo, workspace, cfg, days=7)

    class HallucinatingPlannerLLM:
        provider = "openai_compat"
        model = "gpt-4o-mini"

        def complete(self, messages, *, tools=None, json_mode=False) -> LLMResponse:
            bad_spec = {
                "title": "Sparse Attention Weekly",
                "subtitle": "Group Meeting",
                "lang": "en",
                "slides": [
                    {"layout": "cover", "title": "Sparse Attention Weekly"},
                    {
                        "layout": "literature_grid",
                        "section": "Literature",
                        "title": "Key Papers",
                        "bullets": [
                            "Confirmed [@vaswani2017_attention] and bogus [@fake2026_hallucination]."
                        ],
                        "paper_ids": ["vaswani2017_attention", "fake2026_hallucination"],
                    },
                    {
                        "layout": "experiment_figure",
                        "section": "Results",
                        "title": "Valid Figure",
                        "artifact_id": valid_art_id,
                        "bullets": ["Accuracy 0.915"],
                    },
                    {
                        "layout": "experiment_figure",
                        "section": "Results",
                        "title": "Ghost Figure",
                        "artifact_id": "art_does_not_exist",
                        "bullets": ["Should drop missing artifact safely"],
                    },
                ],
            }
            return LLMResponse(
                content=json.dumps(bad_spec),
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=100),
                model="gpt-4o-mini",
                provider="openai_compat",
            )

    deck, warnings = plan_deck_spec(
        bundle, repo, llm=HallucinatingPlannerLLM(), use_llm=True, lang="en"
    )
    assert any("fake2026_hallucination" in w for w in warnings)
    assert any("art_does_not_exist" in w for w in warnings)
    assert deck.slides[1].paper_ids == ["vaswani2017_attention"]
    assert "[@fake2026_hallucination UNVERIFIED]" in deck.slides[1].bullets[0]
    assert deck.slides[2].artifact_id == valid_art_id
    assert deck.slides[3].artifact_id is None

    out_pptx = workspace.reports_dir / "guarded_meeting.pptx"
    render_deck_to_pptx(deck, bundle, repo, out_pptx)
    assert Path(out_pptx).is_file()


def test_renderer_never_leaves_blank_metrics_slide_and_auto_extracts_doi_footnotes(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    """Regression test for real-world LLM specs omitting table_headers, kpis, or paper_ids."""
    _seed_weekly_workspace(repo, workspace)
    cfg = load_config(workspace.root)
    bundle = aggregate_weekly_evidence(repo, workspace, cfg, days=7)

    class SparseLLM:
        provider = "openai_compat"
        model = "glm-5.3-flash"

        def complete(self, messages, *, tools=None, json_mode=False) -> LLMResponse:
            sparse_spec = {
                "title": "Sparse Spec Test",
                "lang": "zh-CN",
                "slides": [
                    {"layout": "cover", "title": "Sparse Spec Test", "subtitle": None},
                    {"layout": "overview", "title": "本周概览", "subtitle": None, "bullets": ["完成全部测试"]},
                    {
                        "layout": "literature_grid",
                        "title": "核心文献",
                        "bullets": ["Transformer (vaswani2017_attention): 28.4 BLEU"],
                        # Intentionally omits paper_ids!
                    },
                    {
                        "layout": "metrics_table",
                        "title": "实验对比",
                        # Intentionally omits table_headers and table_rows!
                    },
                ],
            }
            return LLMResponse(
                content=json.dumps(sparse_spec, ensure_ascii=False),
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=80, completion_tokens=80),
                model="glm-5.3-flash",
                provider="openai_compat",
            )

    deck, _ = plan_deck_spec(bundle, repo, llm=SparseLLM(), use_llm=True, lang="zh")
    # Auto-extracted verified paper_id from bullet text!
    assert "vaswani2017_attention" in deck.slides[2].paper_ids

    out_pptx = workspace.reports_dir / "sparse_fixed.pptx"
    render_deck_to_pptx(deck, bundle, repo, out_pptx)
    prs = Presentation(str(out_pptx))

    # Slide 4 (metrics_table) MUST have a real fallback table, NEVER blank!
    assert any(s.has_table for s in prs.slides[3].shapes)
    # Slide 3 (literature) MUST render the verified DOI footnote at bottom!
    slide3_text = "\n".join(s.text_frame.text for s in prs.slides[2].shapes if s.has_text_frame)
    assert "10.48550/arXiv.1706.03762" in slide3_text
    # Slide 1 & 2 MUST auto-hydrate KPI cards!
    slide2_text = "\n".join(s.text_frame.text for s in prs.slides[1].shapes if s.has_text_frame)
    assert "已验真文献" in slide2_text


def test_overview_two_kpi_cards_span_full_width_symmetrically(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    _seed_weekly_workspace(repo, workspace)
    cfg = load_config(workspace.root)
    bundle = aggregate_weekly_evidence(repo, workspace, cfg, days=7)
    from labclaw.ppt.spec import DeckSpec, KPICard, SlideSpec

    deck = DeckSpec(
        title="2-KPI Test",
        lang="zh",
        slides=[
            SlideSpec(
                layout="overview",
                title="本周概览",
                kpis=[KPICard(label="验证论据", value="11"), KPICard(label="最佳精度", value="0.91")],
                bullets=["总结要点"],
            )
        ],
    )
    out = workspace.reports_dir / "two_kpi.pptx"
    render_deck_to_pptx(deck, bundle, repo, out)
    prs = Presentation(str(out))
    # Find the two KPI card rectangles at top ~= 1.55 in
    kpi_rects = [
        s for s in prs.slides[0].shapes if abs(s.top - Inches(1.55)) < Inches(0.05) and s.width > Inches(4.0)
    ]
    assert len(kpi_rects) == 2
    right_edge = max(s.left + s.width for s in kpi_rects)
    assert abs(right_edge - Inches(12.68)) < Inches(0.08)


def test_large_literature_uses_concise_two_line_cards_with_full_provenance_notes(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    for i in range(1, 13):
        repo.upsert_paper(
            {
                "paper_id": f"author2024_paper{i}",
                "title": f"A Comprehensive Investigation Into Adaptive KV Cache Quantization Technique Variant {i}",
                "authors": ["Alice Chen", "Bob Smith", "Carol Wu"],
                "year": 2024,
                "doi": f"10.1000/kv.{i}",
                "abstract": (
                    f"Paper {i} demonstrates that 4-bit group quantization retains 93.{i % 9}% recall "
                    "across 32k long-context evaluation benchmarks while cutting GPU VRAM footprint by 3.5x "
                    "compared to standard FP16 key-value caching baselines."
                ),
                "source": "openalex",
                "verification_status": "verified_doi",
            }
        )
    cfg = load_config(workspace.root)
    bundle = aggregate_weekly_evidence(repo, workspace, cfg, days=7)
    deck, warnings = plan_deck_spec(bundle, repo, use_llm=False, lang="zh")
    assert warnings == []

    lit_slides = [s for s in deck.slides if s.layout == "literature_grid"]
    assert len(lit_slides) == 3  # Top-9 paginated cleanly across 3 slides
    for slide in lit_slides:
        assert len(slide.bullets) == 3
        for card in slide.bullets:
            lines = [ln for ln in card.splitlines() if ln.strip()]
            assert len(lines) == 2
            assert len(lines[0]) <= 110
            assert len(lines[1]) <= 115
        assert "[Provenance]" in slide.speaker_notes

    out_pptx = workspace.reports_dir / "large_lit.pptx"
    render_deck_to_pptx(deck, bundle, repo, out_pptx)
    prs = Presentation(str(out_pptx))
    assert len(prs.slides) >= 6


def test_academic_top_nav_themes_takeaway_and_closing_slide(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    """Verify new university top-nav chrome, Booktabs table sizing, takeaway banner, closing slide & themes."""
    _seed_weekly_workspace(repo, workspace)
    cfg = load_config(workspace.root)
    bundle = aggregate_weekly_evidence(repo, workspace, cfg, days=7)
    deck, warnings = plan_deck_spec(bundle, repo, use_llm=False, lang="zh")
    assert warnings == []
    assert deck.slides[-1].layout == "closing"

    for theme_name in ("academic_blue", "academic_green", "academic_purple", "academic_crimson"):
        out_pptx = workspace.reports_dir / f"themed_{theme_name}.pptx"
        render_deck_to_pptx(deck, bundle, repo, out_pptx, theme=theme_name)
        prs = Presentation(str(out_pptx))
        assert len(prs.slides) == len(deck.slides)

        # Verify Booktabs header row stays sleek (<= 0.65 in) across all table slides
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_table:
                    assert shape.table.rows[0].height <= Inches(0.65)

        # Verify top nav tabs + closing slide text present
        slide2_text = "\n".join(s.text_frame.text for s in prs.slides[1].shapes if s.has_text_frame)
        assert "工作总览" in slide2_text
        assert "文献综述" in slide2_text
        closing_text = "\n".join(s.text_frame.text for s in prs.slides[-1].shapes if s.has_text_frame)
        assert "敬请各位老师批评指正" in closing_text


def test_editable_spec_package_guarded_slide_edits_and_logo_render(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    """Verify DeckPackage sidecar save, surgical slide edits, anti-hallucination guards on edit, and --logo."""
    from labclaw.ppt.package import apply_slide_edit, render_deck_package, save_deck_package

    _seed_weekly_workspace(repo, workspace)
    cfg = load_config(workspace.root)
    bundle = aggregate_weekly_evidence(repo, workspace, cfg, days=7)
    deck, _ = plan_deck_spec(bundle, repo, use_llm=False, lang="zh")

    pptx_path = workspace.reports_dir / "editable_meeting.pptx"
    render_deck_to_pptx(deck, bundle, repo, pptx_path)
    spec_path = save_deck_package(deck, bundle, pptx_path=pptx_path, theme="academic_blue")
    assert spec_path.is_file()
    orig_count = len(deck.slides)

    # 1) Update slide 2 title & bullets; try injecting a hallucinated 99.9% metric -> Metric Guard warns!
    res_update = apply_slide_edit(
        spec_path,
        action="update",
        slide_index=2,
        updates={
            "title": "本周核心突破（修订版）",
            "bullets": ["已核验实验达到 99.9% 准确率（测试护栏）"],
            "paper_ids": ["vaswani2017_attention", "fake2026_hallucination"],
        },
        theme="academic_green",
    )
    assert res_update["ok"] is True
    assert res_update["theme"] == "academic_green"
    assert any("fake2026_hallucination" in w for w in res_update["warnings"])
    assert any("99.9" in w for w in res_update["warnings"])

    # 2) Insert a new slide right before closing, then move and delete it
    res_insert = apply_slide_edit(
        spec_path,
        action="insert",
        updates={
            "layout": "next_steps",
            "section": "补充讨论",
            "title": "新增导师问答页",
            "bullets": ["实验一是否需要扩展到 32K 上下文？", "下周补充多卡显存评测。"],
        },
    )
    assert res_insert["slide_count"] == orig_count + 1
    inserted_idx = next(s["index"] for s in res_insert["slides"] if s["title"] == "新增导师问答页")

    res_move = apply_slide_edit(spec_path, action="move", slide_index=inserted_idx, target_index=3)
    assert res_move["slides"][2]["title"] == "新增导师问答页"

    res_del = apply_slide_edit(spec_path, action="delete", slide_index=3)
    assert res_del["slide_count"] == orig_count

    # 3) Re-render with an optional user PNG logo and verify pictures + 16:9 bounds
    logo_path = workspace.root / "lab_logo.png"
    Image.new("RGBA", (200, 200), (12, 73, 148, 255)).save(logo_path)
    res_logo = render_deck_package(
        spec_path,
        theme="academic_purple",
        logo_path=logo_path,
        cite_style="gbt7714",
        save_updated_spec=True,
    )
    assert res_logo["theme"] == "academic_purple"
    assert res_logo["cite_style"] == "gbt7714"

    prs = Presentation(str(pptx_path))
    assert len(prs.slides) == orig_count
    slide2_text = "\n".join(s.text_frame.text for s in prs.slides[1].shapes if s.has_text_frame)
    assert "本周核心突破（修订版）" in slide2_text
    # Cover + content slides (all except closing) carry the user logo, plus 1 experiment figure
    pics = sum(
        1 for sl in prs.slides for sh in sl.shapes if sh.shape_type == MSO_SHAPE_TYPE.PICTURE
    )
    assert pics >= orig_count  # 1 figure + (orig_count - 1) logo placements

    max_w = Inches(13.333)
    max_h = Inches(7.5)
    for sl in prs.slides:
        for sh in sl.shapes:
            assert sh.left >= 0
            assert sh.top >= 0
            assert sh.left + sh.width <= max_w + Inches(0.05)
            assert sh.top + sh.height <= max_h + Inches(0.05)
