"""Plan phase handler: formulate concrete hypotheses and executable experiment plans grounded in literature."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from labclaw.config import ProjectConfig
from labclaw.db.repository import Repository
from labclaw.engine.agent_loop import ResumableAgentLoop
from labclaw.engine.state_machine import PhaseHandler
from labclaw.engine.tools import ToolRegistry
from labclaw.llm.base import LLMClient
from labclaw.llm.budget import BudgetGuard


def build_plan_phase(
    *,
    repo: Repository,
    config: ProjectConfig,
    llm: LLMClient,
    on_event: Callable[[str, dict], None] | None = None,
) -> PhaseHandler:
    def _handle(run_id: str, run_state: dict[str, Any]) -> dict[str, Any]:
        registry = ToolRegistry()

        def _list_verified(args: dict[str, Any]) -> dict[str, Any]:
            papers = repo.list_papers(verified_only=True, limit=20)
            claims = repo.list_citation_claims(verified_only=True)
            return {
                "papers": [
                    {
                        "paper_id": p["paper_id"],
                        "title": p["title"],
                        "year": p.get("year"),
                        "doi": p.get("doi"),
                    }
                    for p in papers
                ],
                "verified_claims": [
                    {
                        "paper_id": c["paper_id"],
                        "claim": c["claim_text"],
                        "snippet": c["evidence_snippet"],
                    }
                    for c in claims[:20]
                ],
            }

        def _list_failures(args: dict[str, Any]) -> dict[str, Any]:
            fails = repo.list_failures()[:10]
            return {
                "failures": [
                    {
                        "failure_id": f["failure_id"],
                        "category": f["category"],
                        "summary": f["summary"],
                        "lesson_learned": f.get("lesson_learned"),
                    }
                    for f in fails
                ]
            }

        registry.register(
            name="list_verified_literature",
            description="List verified papers and snippet-grounded claims stored in SQLite.",
            parameters={"type": "object", "properties": {}},
            handler=_list_verified,
        )
        registry.register(
            name="list_past_failures",
            description="Review prior failed experiments and lessons learned to avoid repeating mistakes.",
            parameters={"type": "object", "properties": {}},
            handler=_list_failures,
        )

        system_prompt = (
            "You are a principal research scientist designing a crisp, falsifiable computational experiment.\n"
            "Inspect verified literature & past failures first, then produce a structured plan with:\n"
            "1. Research Hypothesis (referencing verified [@paper_id] keys)\n"
            "2. Concrete Experiment Script Design (metrics to log into LABCLAW_METRICS_PATH and figures to save into LABCLAW_EXP_DIR/artifacts/)\n"
            "3. Success Criteria & Failure Watchpoints."
        )
        user_prompt = (
            f"Research goal: {run_state['goal']}\n"
            f"Execution target: {run_state['execution_target']}\n"
            "Draft the experiment plan."
        )

        loop = ResumableAgentLoop(
            repo=repo,
            run_id=run_id,
            phase="plan",
            llm=llm,
            budget=BudgetGuard(repo, run_id, config.pricing_overrides),
            tools=registry,
            max_turns=6,
            on_event=on_event,
        )
        plan_text = loop.run(system_prompt=system_prompt, user_prompt=user_prompt)
        return {"plan": plan_text}

    return _handle
