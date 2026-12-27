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
