"""DeckSpec planner: deterministic zero-token builder + optional LLM synthesis + Citation/Asset Guard."""

from __future__ import annotations

import json
import re
from typing import Literal

from labclaw.db.repository import Repository
from labclaw.literature.citation_guard import audit_text_citations
from labclaw.llm.base import LLMClient
from labclaw.llm.budget import BudgetGuard
from labclaw.llm.types import Message
from labclaw.ppt.aggregator import WeeklyEvidenceBundle
from labclaw.ppt.spec import DeckSpec, KPICard, SlideSpec


def _fmt_metric_val(val: object) -> str:
    if isinstance(val, float):
        return f"{val:.4g}"
    if isinstance(val, (list, dict)):
        return f"[{len(val)} items]"
    return str(val)[:28]


def _scalar_metrics(metrics: dict) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for k, v in metrics.items():
        if isinstance(v, (int, float, str, bool)):
            out.append((str(k), _fmt_metric_val(v)))
    return out


def build_deterministic_deck_spec(
    bundle: WeeklyEvidenceBundle,
    *,
    lang: Literal["zh", "en"] = "zh",
) -> DeckSpec:
    """Construct a clean, non-overlapping academic DeckSpec directly from verified SQLite evidence."""
    zh = lang == "zh"
    slides: list[SlideSpec] = []

    # 1. Cover slide
    kpis = [
        KPICard(label="已验真文献" if zh else "Verified Papers", value=str(bundle.kpis.get("verified_papers", 0))),
        KPICard(label="原文核验论据" if zh else "Grounded Claims", value=str(bundle.kpis.get("verified_claims", 0))),
        KPICard(
            label="完成/总实验" if zh else "Experiments",
            value=f"{bundle.kpis.get('experiments_completed', 0)}/{bundle.kpis.get('experiments_total', 0)}",
        ),
        KPICard(label="失败复盘" if zh else "Failures Logged", value=str(bundle.kpis.get("failures", 0))),
    ]
    slides.append(
        SlideSpec(
            layout="cover",
            title=bundle.project_name,
            subtitle=("学术组会周报" if zh else "Weekly Research Group Meeting") + f" · {bundle.date_range_label}",
            kpis=kpis,
            speaker_notes=(
                f"Weekly summary covering {bundle.date_range_label}. "
                f"All citations are verified against Crossref/OpenAlex/arXiv."
            ),
        )
    )

    # 2. Weekly overview slide
    overview_bullets: list[str] = []
    if bundle.papers:
        overview_bullets.append(
            f"文献调研：累计核验 {len(bundle.papers)} 篇高相关论文，沉淀 {bundle.kpis.get('verified_claims', 0)} 条原文可溯源论据。"
            if zh
            else f"Literature: Verified {len(bundle.papers)} papers with {bundle.kpis.get('verified_claims', 0)} snippet-grounded claims."
        )
    if bundle.experiments:
        completed = bundle.kpis.get("experiments_completed", 0)
        overview_bullets.append(
            f"实验推进：共执行 {len(bundle.experiments)} 次实验（成功 {completed} 次），自动归档 {len(bundle.figures)} 张实验图表。"
            if zh
            else f"Experiments: Executed {len(bundle.experiments)} runs ({completed} completed) with {len(bundle.figures)} archived figures."
        )
    if bundle.failures:
        cats = ", ".join(sorted({f.category for f in bundle.failures}))
        overview_bullets.append(
            f"踩坑复盘：记录 {len(bundle.failures)} 条失败案例（涉及 {cats}），均已沉淀根因与规避策略。"
            if zh
            else f"Failures: Documented {len(bundle.failures)} failures ({cats}) with root causes and lessons."
        )
    if not overview_bullets:
        overview_bullets.append(
            "本周暂无新入库记录，请先运行 `labclaw lit` 或 `labclaw run` 沉淀课题数据。"
            if zh
            else "No records captured in this window yet. Run `labclaw lit` or `labclaw run` first."
        )

    slides.append(
        SlideSpec(
            layout="overview",
            section="01 · OVERVIEW" if not zh else "01 · 本周总览",
            title="本周研究进展概览" if zh else "Weekly Progress Overview",
            subtitle=bundle.date_range_label,
            bullets=overview_bullets,
            kpis=kpis,
            paper_ids=[p.paper_id for p in bundle.papers[:3]],
            speaker_notes="High-level recap of literature, experiments, and failures recorded in SQLite.",
        )
    )

    # 3. Literature digest slides (prioritize papers with grounded claims/notes/fulltext, cap at Top-9)
    if bundle.papers:
        ranked_papers = sorted(
            bundle.papers,
            key=lambda p: (
                len(p.verified_claims) > 0,
                bool(p.note_summary),
                bool(p.full_text_source),
                len(p.verified_claims),
            ),
            reverse=True,
        )[:9]
        page_size = 3
        total_pages = (len(ranked_papers) + page_size - 1) // page_size
        extra_note = (
            f"（展示核心 {len(ranked_papers)}/{len(bundle.papers)} 篇，其余见 library.bib）"
            if len(bundle.papers) > len(ranked_papers) and zh
            else (
                f" (top {len(ranked_papers)}/{len(bundle.papers)}; full list in library.bib)"
                if len(bundle.papers) > len(ranked_papers)
                else ""
            )
        )
        for page_idx in range(total_pages):
            chunk = ranked_papers[page_idx * page_size : (page_idx + 1) * page_size]
            bullets: list[str] = []
            notes_lines: list[str] = []
            for p in chunk:
                first = p.authors[0] if p.authors else "Unknown"
                yr = p.year or "n.d."
                tier = f"[{p.full_text_source or 'abstract'}]"
                if p.verified_claims:
                    claim_str = p.verified_claims[0]["claim"]
                    snippet = p.verified_claims[0]["snippet"]
                    bullets.append(f"[@{p.paper_id}] {p.title[:82]} ({first}, {yr}) {tier} — {claim_str[:120]}")
                    notes_lines.append(f"[{p.paper_id}] Verified snippet: \"{snippet}\"")
                elif p.note_summary:
                    bullets.append(f"[@{p.paper_id}] {p.title[:82]} ({first}, {yr}) {tier} — {p.note_summary[:120]}")
                else:
                    bullets.append(f"[@{p.paper_id}] {p.title[:82]} ({first}, {yr}) {tier} — {p.abstract_excerpt[:115]}")

            suffix = f" ({page_idx + 1}/{total_pages})" if total_pages > 1 else ""
            slides.append(
                SlideSpec(
                    layout="literature_grid",
                    section="02 · 文献速览与核验论据" if zh else "02 · VERIFIED LITERATURE",
                    title=("核心文献与可溯源结论" if zh else "Key Literature & Grounded Claims") + suffix,
                    subtitle=(
                        ("仅展示通过 DOI/arXiv 实时核验的入库文献" if zh else "Strictly verified via Crossref / OpenAlex / arXiv")
                        + extra_note
                    ),
                    bullets=bullets,
                    paper_ids=[p.paper_id for p in chunk],
                    speaker_notes="\n".join(notes_lines) or "Verified literature notes.",
                )
            )

    # 4. Experiment figure slides (one clean two-column slide per figure, up to 6 figures)
    exp_by_id = {e.exp_id: e for e in bundle.experiments}
    for idx, fig in enumerate(bundle.figures[:6], start=1):
        exp = exp_by_id.get(fig.exp_id or "")
        bullets = []
        if exp:
            if exp.hypothesis:
                bullets.append(("假设：" if zh else "Hypothesis: ") + exp.hypothesis[:140])
            bullets.append(
                f"{'执行环境' if zh else 'Target'}: {exp.execution_target} | "
                f"{'状态' if zh else 'Status'}: {exp.status}"
            )
            for mk, mv in _scalar_metrics(exp.metrics)[:4]:
                bullets.append(f"{mk}: {mv}")
            if exp.summary:
                bullets.append(exp.summary[:160])
        else:
            bullets.append(fig.caption)

        slides.append(
            SlideSpec(
                layout="experiment_figure",
                section="03 · 实验结果与图表" if zh else "03 · EXPERIMENT RESULTS",
                title=(exp.title if exp else fig.caption)[:68],
                subtitle=f"Fig. {idx} · {fig.path}",
                bullets=bullets[:6],
                artifact_id=fig.artifact_id,
                figure_caption=f"Fig. {idx}: {fig.caption}",
                speaker_notes=f"Artifact: {fig.path} ({fig.artifact_id})",
            )
        )

    # 5. Experiment metrics comparison table (if experiments with scalar metrics exist)
    metric_exps = [e for e in bundle.experiments if _scalar_metrics(e.metrics)]
    if metric_exps:
        metric_keys: list[str] = []
        for e in metric_exps:
            for k, _ in _scalar_metrics(e.metrics):
                if k not in metric_keys:
                    metric_keys.append(k)
        top_keys = metric_keys[:3]
        headers = (
            ["实验名称", "运行环境", "状态", *top_keys]
            if zh
            else ["Experiment", "Target", "Status", *top_keys]
        )
        rows: list[list[str]] = []
        for e in metric_exps[:6]:
            row = [
                e.title[:34],
                e.execution_target[:18],
                e.status,
                *[_fmt_metric_val(e.metrics.get(k, "-")) for k in top_keys],
            ]
            rows.append(row)
        slides.append(
            SlideSpec(
                layout="metrics_table",
                section="03 · 实验指标对比" if zh else "03 · METRICS SUMMARY",
                title="核心实验定量对比" if zh else "Quantitative Experiment Comparison",
                table_headers=headers,
                table_rows=rows,
                speaker_notes="Aggregated directly from verified experiment metrics.json files.",
            )
        )

    # 6. Failure retrospective slides (honest failure analysis for advisor/group discussion!)
    if bundle.failures:
        f_page_size = 4
        for start in range(0, len(bundle.failures), f_page_size):
            chunk = bundle.failures[start : start + f_page_size]
            headers = (
                ["类型", "失败现象", "根因分析", "改进/教训"]
                if zh
                else ["Category", "Failure Summary", "Root Cause", "Lesson / Mitigation"]
            )
            rows = [
                [
                    f.category,
                    f.summary[:72],
                    (f.root_cause or "-")[:72],
                    (f.lesson_learned or ("待下周排查" if zh else "Investigate next week"))[:72],
                ]
                for f in chunk
            ]
            slides.append(
                SlideSpec(
                    layout="failure_retro",
                    section="04 · 失败实验与踩坑复盘" if zh else "04 · FAILURE RETROSPECTIVE",
                    title="本周失败记录与根因复盘" if zh else "Failure Analysis & Lessons Learned",
                    subtitle="如实呈现负结果与异常日志，供组会定位讨论" if zh else "Transparent record of failed runs and diagnostics",
                    table_headers=headers,
                    table_rows=rows,
                    failure_ids=[f.failure_id for f in chunk],
                    speaker_notes="\n".join(f"[{f.failure_id}] {f.category}: {f.summary}" for f in chunk),
                )
            )

    # 7. Next-week plan & discussion questions
    next_bullets: list[str] = []
    if bundle.failures:
        top_cats = ", ".join(sorted({f.category for f in bundle.failures}))
        next_bullets.append(
            f"优先解决本周暴露的 {top_cats} 问题并重跑消融验证。"
            if zh
            else f"Resolve this week's {top_cats} issues and re-run ablations."
        )
    if bundle.papers:
        next_bullets.append(
            f"针对已核验的 {len(bundle.papers)} 篇核心文献补充基线对比实验与公式级复现。"
            if zh
            else f"Extend baseline comparisons grounded in the {len(bundle.papers)} verified papers."
        )
    next_bullets.append(
        "组会待讨论问题：当前指标瓶颈优先优化模型结构还是数据/超参配比？"
        if zh
        else "Discussion with advisor: prioritize architecture changes or data/hyperparameter scaling next?"
    )
    slides.append(
        SlideSpec(
            layout="next_steps",
            section="05 · 下周计划" if zh else "05 · NEXT STEPS",
            title="下周研究计划与组会讨论点" if zh else "Next-Week Plan & Open Questions",
            bullets=next_bullets,
            speaker_notes="Prepared automatically by labclaw for advisor & lab group discussion.",
        )
    )

    return DeckSpec(
        title=bundle.project_name,
        subtitle="学术组会周报" if zh else "Weekly Research Group Meeting",
        author=bundle.author,
        lab_name=bundle.lab_name,
        date_range=bundle.date_range_label,
        lang=lang,
        slides=slides,
    )


def validate_deck_spec(
    spec: DeckSpec,
    bundle: WeeklyEvidenceBundle,
    repo: Repository,
) -> tuple[DeckSpec, list[str]]:
    """Enforce Citation Guard & Asset Guard on any LLM-generated DeckSpec before rendering."""
    warnings: list[str] = []
    valid_figures = bundle.figure_map()
    valid_papers = bundle.paper_map()

    cleaned_slides: list[SlideSpec] = []
    for idx, slide in enumerate(spec.slides, start=1):
        # 1) Verify every referenced paper_id exists and is verified in SQLite
        safe_pids: list[str] = []
        for pid in slide.paper_ids:
            row = repo.get_paper(pid)
            if row and row["verification_status"] in {"verified_doi", "verified_arxiv"}:
                if pid not in safe_pids:
                    safe_pids.append(pid)
            else:
                warnings.append(f"Slide {idx}: stripped unverified paper_id '{pid}'.")

        # 2) Verify artifact_id exists on disk
        safe_artifact_id = slide.artifact_id
        if safe_artifact_id and safe_artifact_id not in valid_figures:
            warnings.append(f"Slide {idx}: dropped missing figure artifact_id '{safe_artifact_id}'.")
            safe_artifact_id = None

        # 3) Audit inline citations across bullets AND auto-link mentioned verified paper_ids
        #    so academic DOI / arXiv footnotes always appear at the bottom of literature slides.
        safe_bullets: list[str] = []
        for b in slide.bullets:
            audit = audit_text_citations(repo, b)
            if not audit.ok:
                warnings.extend(f"Slide {idx}: {v}" for v in audit.violations)
                safe_bullets.append(audit.annotated_text)
            else:
                safe_bullets.append(b)
                for vid in audit.verified_paper_ids:
                    if vid not in safe_pids:
                        safe_pids.append(vid)
            for known_pid in valid_papers:
                if known_pid in b and known_pid not in safe_pids:
                    safe_pids.append(known_pid)

        # Also check table cells for mentioned verified paper_ids
        for row_cells in slide.table_rows:
            row_blob = " ".join(str(c) for c in row_cells)
            for known_pid in valid_papers:
                if known_pid in row_blob and known_pid not in safe_pids:
                    safe_pids.append(known_pid)

        cleaned_slides.append(
            slide.model_copy(
                update={
                    "paper_ids": safe_pids,
                    "artifact_id": safe_artifact_id,
                    "bullets": safe_bullets,
                }
            )
        )

    return spec.model_copy(update={"slides": cleaned_slides}), warnings


def _extract_json_block(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return fenced.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def plan_deck_spec(
    bundle: WeeklyEvidenceBundle,
    repo: Repository,
    *,
    llm: LLMClient | None = None,
    budget: BudgetGuard | None = None,
    lang: Literal["zh", "en"] = "zh",
    use_llm: bool = True,
) -> tuple[DeckSpec, list[str]]:
    """Generate a validated DeckSpec using LLM synthesis (with deterministic fallback)."""
    if not use_llm or llm is None:
        base = build_deterministic_deck_spec(bundle, lang=lang)
        return validate_deck_spec(base, bundle, repo)

    system_prompt = (
        "You are an academic research presentation planner. Given a JSON bundle of VERIFIED "
        "papers (with grounded evidence snippets), experiment results, existing figure artifact_ids, "
        "and failure records from the past week, synthesize a concise, honest academic group-meeting "
        "presentation as a single JSON object matching the EXACT DeckSpec schema below.\n"
        "STRICT RULES:\n"
        "1. NEVER invent papers, DOIs, metrics, or artifact_ids. Only use IDs present in the bundle.\n"
        "2. Allowed slide layouts and REQUIRED fields:\n"
        "   - cover: {layout:'cover', title, subtitle, kpis:[{label,value},...], speaker_notes}\n"
        "   - overview: {layout:'overview', section, title, subtitle, kpis:[{label,value},...], bullets:[...], speaker_notes}\n"
        "   - literature_grid: {layout:'literature_grid', section, title, subtitle, bullets:[<=3 concise items], paper_ids:['id1',...], speaker_notes}\n"
        "   - experiment_figure: {layout:'experiment_figure', section, title, subtitle, artifact_id:'art_...', figure_caption, bullets:[<=5 items], speaker_notes}\n"
        "   - metrics_table: {layout:'metrics_table', section, title, table_headers:['Col1',...], table_rows:[['v1',...],...], speaker_notes} (MUST populate table_headers & table_rows!)\n"
        "   - failure_retro: {layout:'failure_retro', section, title, subtitle, table_headers:['Category','Failure','Root Cause','Lesson'], table_rows:[[...],...], failure_ids:[...], speaker_notes}\n"
        "   - next_steps: {layout:'next_steps', section, title, bullets:[<=5 items], speaker_notes}\n"
        "3. Include `paper_ids` on every literature slide so verified DOI/arXiv footnotes render automatically.\n"
        "4. Include `failure_retro` whenever failures exist in the bundle.\n"
        "5. Keep bullets concise (<= 5 bullets per slide, <= 120 chars each) so slides stay clean.\n"
        f"6. Output language: {'Chinese (Simplified)' if lang == 'zh' else 'English'}.\n"
        "7. Output strictly valid JSON with top-level keys: title, subtitle, author, lab_name, date_range, lang, slides."
    )
    user_prompt = json.dumps(bundle.model_dump(mode="json"), ensure_ascii=False)
    messages = [
        Message(role="system", content=system_prompt),
        Message(role="user", content=user_prompt),
    ]

    if budget is not None:
        budget.preflight_check(llm.model, messages)

    resp = llm.complete(messages, json_mode=True)
    if budget is not None:
        budget.record_and_check_postflight(
            step_id=None,
            provider=resp.provider,
            model=resp.model,
            usage=resp.usage,
        )

    try:
        raw = json.loads(_extract_json_block(resp.content))
        spec = DeckSpec.model_validate(raw)
        if not spec.slides:
            raise ValueError("LLM returned empty slides list")
        return validate_deck_spec(spec, bundle, repo)
    except Exception as exc:
        fallback = build_deterministic_deck_spec(bundle, lang=lang)
        validated, warnings = validate_deck_spec(fallback, bundle, repo)
        warnings.insert(0, f"LLM DeckSpec parse failed ({exc}); used deterministic academic template.")
        return validated, warnings
