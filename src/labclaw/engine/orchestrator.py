"""High-level orchestrator wiring all 5 research phases, remote SSH reconciler, and PPTX phase."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from labclaw.config import ProjectConfig, WorkspacePaths
from labclaw.db.repository import Repository
from labclaw.engine.phases import (
    build_analyze_phase,
    build_experiment_phase,
    build_literature_phase,
    build_plan_phase,
)
from labclaw.engine.state_machine import ResearchStateMachine
from labclaw.executors.local import LocalVenvExecutor
from labclaw.executors.safety import SafetyDecision
from labclaw.executors.ssh import SSHDetachedExecutor
from labclaw.literature.service import LiteratureService
from labclaw.llm import BudgetGuard, LLMClient, build_llm_client
from labclaw.ppt import (
    aggregate_weekly_evidence,
    plan_deck_spec,
    render_deck_to_pptx,
    save_deck_package,
)


def build_state_machine(
    *,
    repo: Repository,
    paths: WorkspacePaths,
    config: ProjectConfig,
    strong_llm: LLMClient | None = None,
    fast_llm: LLMClient | None = None,
    lit_service: LiteratureService | None = None,
    local_executor: LocalVenvExecutor | None = None,
    ssh_executor: SSHDetachedExecutor | None = None,
    auto_approve: bool | None = None,
    confirmer: Callable[[SafetyDecision], bool] | None = None,
    top_k: int | None = None,
    ppt_days: int | None = None,
    ppt_lang: str | None = None,
    ppt_use_llm: bool = True,
    on_event: Callable[[str, dict], None] | None = None,
) -> ResearchStateMachine:
    """Assemble a complete resumable ResearchStateMachine across all v0.1 phases."""
    s_llm = strong_llm or build_llm_client(config.strong_model)
    f_llm = fast_llm or (build_llm_client(config.get_fast_model()) if strong_llm is None else strong_llm)
    lit = lit_service or LiteratureService(repo=repo, paths=paths, config=config.literature)
    local_exec = local_executor or LocalVenvExecutor(
        repo=repo,
        paths=paths,
        config=config.execution,
        auto_approve=auto_approve,
        confirmer=confirmer,
    )
    ssh_exec = ssh_executor or SSHDetachedExecutor(
        repo=repo,
        paths=paths,
        config=config.execution,
        project_name=config.project_name,
        auto_approve=auto_approve,
        confirmer=confirmer,
    )

    def _ppt_phase(run_id: str, run_state: dict[str, Any]) -> dict[str, Any]:
        days = ppt_days or config.ppt.default_days
        lang = ppt_lang or config.ppt.default_lang
        bundle = aggregate_weekly_evidence(repo, paths, config, days=days)
        deck, warnings = plan_deck_spec(
            bundle,
            repo,
            llm=s_llm if ppt_use_llm else None,
            budget=BudgetGuard(repo, run_id, config.pricing_overrides) if ppt_use_llm else None,
            lang="zh" if lang == "zh" else "en",
            use_llm=ppt_use_llm,
        )
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M")
        out_path = paths.reports_dir / f"group_meeting_{stamp}.pptx"
        tpl = Path(config.ppt.template_path) if config.ppt.template_path else None
        logo = Path(config.ppt.logo_path) if config.ppt.logo_path else None
        render_deck_to_pptx(
            deck, bundle, repo, out_path, template_path=tpl, theme=config.ppt.theme, logo_path=logo
        )
        spec_path = save_deck_package(
            deck,
            bundle,
            pptx_path=out_path,
            theme=config.ppt.theme,
            template_path=tpl,
            logo_path=logo,
        )
        repo.add_artifact(
            run_id=run_id,
            kind="pptx",
            path=str(out_path.relative_to(paths.root)),
            caption=f"Weekly academic group meeting PPT ({days}d)",
            mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )
        return {
            "pptx_path": str(out_path),
            "spec_path": str(spec_path),
            "slide_count": len(deck.slides),
            "warnings": warnings,
        }

    handlers = {
        "literature": build_literature_phase(
            repo=repo,
            paths=paths,
            config=config,
            llm=f_llm,
            lit_service=lit,
            top_k=top_k,
            on_event=on_event,
        ),
        "plan": build_plan_phase(repo=repo, config=config, llm=s_llm, on_event=on_event),
        "experiment": build_experiment_phase(
            repo=repo,
            config=config,
            llm=s_llm,
            local_executor=local_exec,
            ssh_executor=ssh_exec,
            on_event=on_event,
        ),
        "analyze": build_analyze_phase(
            repo=repo, paths=paths, config=config, llm=s_llm, on_event=on_event
        ),
        "ppt": _ppt_phase,
    }

    def _reconcile_remote(run_id: str) -> None:
        ssh_exec.reconcile_run_jobs(run_id, wait=True)

    return ResearchStateMachine(
        repo=repo,
        phase_handlers=handlers,
        remote_reconciler=_reconcile_remote,
    )
