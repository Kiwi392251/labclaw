"""Analyze phase handler: synthesize citation-audited Markdown research report from SQLite evidence."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from labclaw.config import ProjectConfig, WorkspacePaths
from labclaw.db.repository import Repository
from labclaw.engine.agent_loop import ResumableAgentLoop
from labclaw.engine.metric_guard import audit_experiment_metrics
from labclaw.engine.state_machine import PhaseHandler
from labclaw.engine.tools import ToolRegistry
from labclaw.literature.citation_guard import audit_text_citations
from labclaw.llm.base import LLMClient
from labclaw.llm.budget import BudgetGuard


def build_analyze_phase(
    *,
    repo: Repository,
    paths: WorkspacePaths,
    config: ProjectConfig,
    llm: LLMClient,
    on_event: Callable[[str, dict], None] | None = None,
) -> PhaseHandler:
    def _handle(run_id: str, run_state: dict[str, Any]) -> dict[str, Any]:
        registry = ToolRegistry()

        def _get_run_evidence(args: dict[str, Any]) -> dict[str, Any]:
            exps = repo.list_experiments(run_id=run_id)
            figs = repo.list_artifacts(kind="figure", run_id=run_id)
            fails = repo.list_failures(run_id=run_id)
            papers = repo.list_papers(verified_only=True, limit=15)
            claims = repo.list_citation_claims(verified_only=True)[:20]
            return {
                "experiments": [
                    {
                        "exp_id": e["exp_id"],
                        "title": e["title"],
                        "status": e["status"],
                        "metrics": e.get("metrics"),
                    }
                    for e in exps
                ],
                "figures": [{"artifact_id": f["artifact_id"], "path": f["path"], "caption": f.get("caption")} for f in figs],
                "failures": [
                    {
                        "failure_id": f["failure_id"],
                        "exp_id": f.get("exp_id"),
                        "category": f["category"],
                        "summary": f["summary"],
                        "root_cause": f.get("root_cause"),
                        "lesson_learned": f.get("lesson_learned"),
                        "raw_traceback_tail": (f.get("raw_traceback") or "")[-1200:],
                    }
                    for f in fails
                ],
                "verified_papers": [
                    {"paper_id": p["paper_id"], "title": p["title"], "doi": p.get("doi"), "arxiv_id": p.get("arxiv_id")}
                    for p in papers
                ],
                "verified_claims": [
                    {"paper_id": c["paper_id"], "claim": c["claim_text"], "snippet": c["evidence_snippet"]}
                    for c in claims
                ],
            }

        registry.register(
            name="get_run_evidence",
            description="Fetch all experiments, figures, failures, and verified papers/claims for this run.",
            parameters={"type": "object", "properties": {}},
            handler=_get_run_evidence,
        )

        system_prompt = (
            "You are a scientific analyst writing a crisp, honest Markdown research log for this run.\n"
            "Call `get_run_evidence`, then produce a report covering: Key Findings, Quantitative Results, "
            "Failure Post-Mortems, and Next Steps. Use `[@paper_id]` syntax ONLY for verified papers "
            "(refer to figures/artifacts by filename or plain artifact_id without `@`)."
        )
        user_prompt = f"Analyze completed run '{run_id}' for goal: {run_state['goal']}"

        loop = ResumableAgentLoop(
            repo=repo,
            run_id=run_id,
            phase="analyze",
            llm=llm,
            budget=BudgetGuard(repo, run_id, config.pricing_overrides),
            tools=registry,
            max_turns=6,
            on_event=on_event,
        )
        report_md = loop.run(system_prompt=system_prompt, user_prompt=user_prompt)

        audit = audit_text_citations(repo, report_md)
        if not audit.ok:
            repo.add_failure(
                run_id=run_id,
                category="citation_error",
                summary="Unverified citation flagged during analyze phase.",
                root_cause="; ".join(audit.violations),
                lesson_learned="Restrict all inline citations to verified SQLite paper_ids.",
            )
            report_md = audit.annotated_text

        exps = repo.list_experiments(run_id=run_id)
        verified_claims = repo.list_citation_claims(verified_only=True)[:40]
        ref_texts = [
            f"{c.get('claim_text', '')} {c.get('evidence_snippet', '')}" for c in verified_claims
        ]
        metric_audit = audit_experiment_metrics(
            report_md, exps, allowed_reference_texts=ref_texts
        )
        if not metric_audit.ok:
            repo.add_failure(
                run_id=run_id,
                category="metric_mismatch",
                summary="Ungrounded experimental metric value flagged during analyze phase.",
                root_cause="; ".join(metric_audit.violations),
                lesson_learned="Report only exact numeric values observed in completed experiment metrics.json.",
            )
            warn_lines = "\n".join(f"- {v}" for v in metric_audit.violations)
            report_md = (
                f"{report_md.rstrip()}\n\n---\n\n"
                f"## Automated Metric Grounding Warnings\n\n{warn_lines}\n"
            )

        report_path = paths.reports_dir / f"run_{run_id}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_md, encoding="utf-8")
        repo.add_artifact(
            run_id=run_id,
            kind="log",
            path=str(report_path.relative_to(paths.root)),
            caption=f"Analysis report for {run_id}",
            mime_type="text/markdown",
        )
        return {
            "report_path": str(report_path),
            "citation_ok": audit.ok,
            "metric_ok": metric_audit.ok,
            "violations": [*audit.violations, *metric_audit.violations],
        }

    return _handle
