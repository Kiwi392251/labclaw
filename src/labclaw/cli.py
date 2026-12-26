"""CLI entrypoint for labclaw."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import typer
from rich.table import Table

from labclaw import __version__
from labclaw.config import (
    MODEL_PRESETS,
    WorkspacePaths,
    find_workspace_root,
    load_config,
    render_default_config_toml,
)
from labclaw.db import Database, Repository
from labclaw.engine.orchestrator import build_state_machine
from labclaw.engine.state_machine import RunOutcome
from labclaw.errors import LabClawError, RemoteJobWaitingError
from labclaw.executors import LocalVenvExecutor, SafetyDecision, SSHDetachedExecutor
from labclaw.literature import LiteratureService
from labclaw.llm import build_llm_client
from labclaw.ppt import aggregate_weekly_evidence, plan_deck_spec, render_deck_to_pptx
from labclaw.ui import (
    console,
    print_banner,
    print_budget_pause,
    print_error,
    print_network_pause,
    print_step_pause,
    print_success,
    print_warning,
    render_failures_table,
    render_runs_table,
)

app = typer.Typer(
    name="labclaw",
    help="Lightweight, open-source, BYOK AI research agent CLI.",
    no_args_is_help=True,
    add_completion=False,
)
config_app = typer.Typer(help="Inspect BYOK configuration, API keys, and SSH readiness.")
app.add_typer(config_app, name="config")


def _interactive_confirmer(decision: SafetyDecision) -> bool:
    if not sys.stdin.isatty():
        return False
    print_warning(f"Approval required ({decision.level}): {decision.reason}")
    console.print(f"  Command: [bold]{decision.command}[/bold]")
    return typer.confirm("Allow execution?", default=False)


def _log_event(event: str, data: dict) -> None:
    if event == "llm_done":
        tag = f"\\[{data['phase']} turn {data['turn']}]"
        console.print(
            f"  [dim]{tag}[/dim] "
            f"tools={data['tool_calls']} | call=${data['cost_usd']:.4f} | total=${data['spent_usd']:.4f}"
        )
    elif event == "tool_done":
        icon = "[green]✓[/green]" if data.get("ok") else "[yellow]![/yellow]"
        tag = f"\\[{data['phase']}]"
        console.print(f"  {icon} [dim]{tag}[/dim] tool `{data['tool']}`")


def _render_outcome(outcome: RunOutcome) -> None:
    if outcome.status == "completed":
        print_success(
            f"Run {outcome.run_id} completed (spent ${outcome.spent_usd:.4f} / ${outcome.max_budget_usd:.2f})."
        )
        if "ppt" in outcome.phase_outputs:
            print_success(f"Weekly PPTX: {outcome.phase_outputs['ppt']['pptx_path']}")
        return
    if outcome.status == "paused_budget":
        print_budget_pause(outcome.run_id, outcome.spent_usd, outcome.max_budget_usd)
        raise typer.Exit(2)
    if outcome.status == "paused_steps":
        print_step_pause(
            outcome.run_id,
            outcome.current_phase,
            outcome.current_step,
            outcome.max_steps,
            outcome.spent_usd,
        )
        raise typer.Exit(4)
    if outcome.status in {"paused_network", "waiting_remote"}:
        print_network_pause(
            outcome.run_id,
            outcome.message,
            waiting_remote=(outcome.status == "waiting_remote"),
        )
        raise typer.Exit(3)
    if outcome.status == "paused_user":
        print_warning(f"Run {outcome.run_id} paused by user. Resume with `labclaw resume {outcome.run_id}`.")
        raise typer.Exit(130)
    print_error(f"Run {outcome.run_id} failed: {outcome.message}")
    raise typer.Exit(1)


def _require_workspace() -> tuple[WorkspacePaths, object]:
    try:
        root = find_workspace_root()
        return WorkspacePaths(root), load_config(root)
    except LabClawError as exc:
        print_error(str(exc))
        raise typer.Exit(1) from exc


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"labclaw {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show labclaw version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    return None


@app.command("init")
def cmd_init(
    directory: Path = typer.Argument(
        Path("."), help="Directory to initialize as a labclaw research workspace."
    ),
    name: str | None = typer.Option(None, "--name", "-n", help="Research project name."),
    preset: str | None = typer.Option(
        None,
        "--preset",
        "-p",
        help="One-click BYOK provider preset: glm, deepseek, openai, claude, openrouter, ollama.",
    ),
    provider: str | None = typer.Option(
        None, "--provider", help="LLM protocol override: openai_compat or anthropic."
    ),
    model: str | None = typer.Option(None, "--model", help="Default strong model override."),
    api_key_env: str | None = typer.Option(
        None, "--api-key-env", help="Env var holding your BYOK API key."
    ),
    base_url: str | None = typer.Option(None, "--base-url", help="Optional custom API base URL."),
    ssh_host: str | None = typer.Option(
        None, "--ssh", help="Optional default SSH host alias from ~/.ssh/config."
    ),
    author: str = typer.Option("", "--author", help="Author name for group-meeting PPT cover."),
    lab_name: str = typer.Option("", "--lab", help="Lab or group name for PPT cover."),
    force: bool = typer.Option(False, "--force", help="Overwrite existing config.toml if present."),
) -> None:
    """Initialize a Git-style local labclaw research workspace (.labclaw/ + artifacts)."""
    preset_cfg = MODEL_PRESETS["openai"]
    if preset is not None:
        key = preset.strip().lower()
        if key not in MODEL_PRESETS:
            valid = ", ".join(sorted(MODEL_PRESETS))
            print_error(f"Unknown preset '{preset}'. Available presets: {valid}")
            raise typer.Exit(1)
        preset_cfg = MODEL_PRESETS[key]

    resolved_provider = provider or str(preset_cfg["provider"])
    resolved_model = model or str(preset_cfg["model"])
    resolved_key_env = api_key_env or str(preset_cfg["api_key_env"])
    resolved_base_url = base_url if base_url is not None else preset_cfg["base_url"]
    resolved_stream = bool(preset_cfg["stream"]) if resolved_provider == "openai_compat" else False
    resolved_max_tokens = preset_cfg["max_tokens"]
    resolved_extra_body = dict(preset_cfg["extra_body"])

    root = directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    paths = WorkspacePaths(root)
    paths.ensure_dirs()

    project_name = name or root.name
    if force or not paths.config_path.exists():
        toml_text = render_default_config_toml(
            project_name,
            provider=resolved_provider,
            model=resolved_model,
            api_key_env=resolved_key_env,
            base_url=resolved_base_url,
            ssh_host=ssh_host,
            author=author,
            lab_name=lab_name,
            stream=resolved_stream,
            max_tokens=resolved_max_tokens,
            extra_body=resolved_extra_body,
        )
        paths.config_path.write_text(toml_text, encoding="utf-8")

    with Database(paths.db_path):
        pass

    print_banner("labclaw workspace initialized", str(paths.root))
    print_success(f"Model: {resolved_provider}:{resolved_model} (env={resolved_key_env})")
    print_success(f"Config: {paths.config_path}")
    print_success(f"SQLite WAL state DB: {paths.db_path}")
    print_success("Artifact dirs: papers/, experiments/, reports/")
    if preset != "ollama":
        console.print(
            f"\n[dim]Next step:[/dim]  export {resolved_key_env}=\"<your-api-key>\" && labclaw config doctor"
        )


@app.command("lit")
def cmd_lit(
    query: str = typer.Argument(..., help="Literature search query or research topic."),
    top_k: int | None = typer.Option(None, "--top-k", "-k", help="Top-K papers to fetch full text for."),
    source: str = typer.Option(
        "both",
        "--source",
        help="Literature source: both, openalex (best for non-CS/physics fields), or arxiv.",
    ),
    max_budget: float | None = typer.Option(None, "--max-budget", help="Hard USD budget cap."),
    no_llm: bool = typer.Option(
        False,
        "--no-llm",
        help="Run free OpenAlex/arXiv retrieval, DOI verification, and HTML/PDF download without LLM spend.",
    ),
) -> None:
    """Search OpenAlex & arXiv, live-verify DOIs/arXiv IDs, and fetch Top-K HTML/PDF full text."""
    paths, cfg = _require_workspace()
    k = top_k or cfg.literature.default_top_k
    chosen_source = source.strip().lower()
    if chosen_source not in {"both", "openalex", "arxiv"}:
        print_error(f"Invalid --source '{source}'. Choose one of: both, openalex, arxiv.")
        raise typer.Exit(1)

    with Database(paths.db_path) as db:
        repo = Repository(db)
        if no_llm:
            print_banner("Literature Search & DOI Verification (Zero-Token Mode)", query)
            svc = LiteratureService(repo=repo, paths=paths, config=cfg.literature)
            try:
                papers = svc.search_and_verify(
                    query,
                    limit_per_source=max(k, 5),
                    verify_limit=max(k * 2, 6),
                    sources=chosen_source,
                    on_progress=lambda msg: console.print(f"  [dim]• {msg}[/dim]"),
                )
                verified = [
                    p
                    for p in papers
                    if p["verification_status"] in {"verified_doi", "verified_arxiv"}
                ]
                for idx, p in enumerate(verified[:k], start=1):
                    console.print(
                        f"  [dim]• Fetching full text [{idx}/{min(k, len(verified))}]: {p['paper_id']}...[/dim]"
                    )
                    ft = svc.read_fulltext(p["paper_id"])
                    if ft is not None:
                        console.print(
                            f"    [green]✓[/green] Loaded full text via [cyan]{ft.source}[/cyan] ({len(ft.text)} chars)"
                        )
                    else:
                        console.print("    [yellow]![/yellow] Full text unavailable; kept verified abstract.")
            except LabClawError as exc:
                print_error(str(exc))
                raise typer.Exit(1) from exc
            finally:
                svc.close()

            table = Table(title=f"Verified Papers ({len(verified)}/{len(papers)})")
            table.add_column("Paper ID", style="cyan")
            table.add_column("Status", style="green")
            table.add_column("Year")
            table.add_column("Identifier")
            table.add_column("Title")
            for p in verified:
                ident = p.get("doi") or f"arXiv:{p.get('arxiv_id')}"
                table.add_row(
                    str(p["paper_id"]),
                    str(p["verification_status"]),
                    str(p.get("year") or "-"),
                    str(ident),
                    str(p["title"])[:65],
                )
            console.print(table)
            print_success(f"Exported BibTeX: {paths.bibtex_path}")
            print_success(f"Exported digest: {paths.digest_path}")
            return

        print_banner("Literature Agent Phase", query)
        try:
            sm = build_state_machine(
                repo=repo,
                paths=paths,
                config=cfg,
                top_k=k,
                on_event=_log_event,
            )
        except LabClawError as exc:
            print_error(str(exc))
            raise typer.Exit(1) from exc

        outcome = sm.start_run(
            goal=query,
            target_phases=["literature"],
            max_budget_usd=max_budget or cfg.default_max_budget_usd,
            max_steps=cfg.default_max_steps,
            config_snapshot=cfg.model_dump(mode="json"),
        )
        _render_outcome(outcome)


@app.command("exp")
def cmd_exp(
    goal: str = typer.Argument(..., help="Experiment description or title."),
    script: Path | None = typer.Option(
        None,
        "--script",
        "-s",
        help="Run an existing local Python script directly (zero LLM spend) locally or over SSH.",
    ),
    ssh: str | None = typer.Option(
        None, "--ssh", help="SSH host alias from ~/.ssh/config for detached remote execution."
    ),
    max_budget: float | None = typer.Option(None, "--max-budget", help="Hard USD budget cap."),
    auto_approve: bool = typer.Option(
        False, "--auto-approve", "-y", help="Skip interactive confirmation for CONFIRM-level actions."
    ),
) -> None:
    """Run an experiment directly (--script) or via the bounded experiment agent phase."""
    paths, cfg = _require_workspace()
    ssh_host = ssh or cfg.execution.default_ssh_host
    target = f"ssh:{ssh_host}" if ssh_host else "local"

    with Database(paths.db_path) as db:
        repo = Repository(db)
        if script is not None:
            if not script.is_file():
                print_error(f"Script file not found: {script}")
                raise typer.Exit(1)
            script_text = script.read_text(encoding="utf-8")
            run = repo.create_run(
                goal=goal,
                target_phases=["experiment"],
                execution_target=target,
                max_budget_usd=max_budget or cfg.default_max_budget_usd,
                max_steps=cfg.default_max_steps,
            )
            repo.update_run_status(run["run_id"], status="running")
            try:
                if ssh_host:
                    ssh_exec = SSHDetachedExecutor(
                        repo=repo,
                        paths=paths,
                        config=cfg.execution,
                        project_name=cfg.project_name,
                        auto_approve=auto_approve or cfg.execution.auto_approve,
                        confirmer=_interactive_confirmer,
                    )
                    job = ssh_exec.submit_script(
                        run_id=run["run_id"],
                        ssh_host=ssh_host,
                        title=goal,
                        script_content=script_text,
                    )
                    print_success(f"Submitted detached SSH job {job['job_id']} (PID={job.get('remote_pid')}) on {ssh_host}")
                    res = ssh_exec.wait_and_sync(job)
                else:
                    local_exec = LocalVenvExecutor(
                        repo=repo,
                        paths=paths,
                        config=cfg.execution,
                        auto_approve=auto_approve or cfg.execution.auto_approve,
                        confirmer=_interactive_confirmer,
                    )
                    res = local_exec.run_script(
                        run_id=run["run_id"],
                        title=goal,
                        script_content=script_text,
                    )
            except RemoteJobWaitingError as exc:
                repo.update_run_status(run["run_id"], status="waiting_remote")
                print_network_pause(run["run_id"], str(exc), waiting_remote=True)
                raise typer.Exit(3) from exc
            except LabClawError as exc:
                repo.update_run_status(run["run_id"], status="failed")
                print_error(str(exc))
                raise typer.Exit(1) from exc

            repo.update_run_status(
                run["run_id"],
                status="completed" if res.status == "completed" else "failed",
            )
            if res.status == "completed":
                print_success(
                    f"Experiment {res.exp_id} completed! Metrics={res.metrics} | Figures={len(res.figure_paths)}"
                )
            else:
                detail = f" — {res.error_headline}" if res.error_headline else ""
                loc = f" (script.py:{res.failing_line})" if res.failing_line else ""
                print_error(
                    f"Experiment {res.exp_id} {res.status} (exit={res.exit_code}, category={res.failure_category})"
                    f"{loc}{detail}. Logged failure {res.failure_id}."
                )
                if res.code_context:
                    console.print(f"[dim]{res.code_context}[/dim]")
                raise typer.Exit(1)
            return

        print_banner("Experiment Agent Phase", f"{goal} ({target})")
        try:
            sm = build_state_machine(
                repo=repo,
                paths=paths,
                config=cfg,
                auto_approve=auto_approve or cfg.execution.auto_approve,
                confirmer=_interactive_confirmer,
                on_event=_log_event,
            )
        except LabClawError as exc:
            print_error(str(exc))
            raise typer.Exit(1) from exc

        outcome = sm.start_run(
            goal=goal,
            target_phases=["experiment"],
            execution_target=target,
            max_budget_usd=max_budget or cfg.default_max_budget_usd,
            max_steps=cfg.default_max_steps,
            config_snapshot=cfg.model_dump(mode="json"),
        )
        _render_outcome(outcome)


@app.command("run")
def cmd_run(
    goal: str = typer.Argument(..., help="End-to-end research objective."),
    phases: str = typer.Option(
        "literature,plan,experiment,analyze",
        "--phases",
        help="Comma-separated ordered phases: literature,plan,experiment,analyze,ppt",
    ),
    ssh: str | None = typer.Option(
        None, "--ssh", help="SSH host alias from ~/.ssh/config for detached remote GPU experiments."
    ),
    max_budget: float | None = typer.Option(None, "--max-budget", help="Hard USD budget cap."),
    max_steps: int | None = typer.Option(None, "--max-steps", help="Maximum LLM step ceiling."),
    ppt: bool = typer.Option(False, "--ppt", help="Append weekly academic PPTX generation phase at the end."),
    auto_approve: bool = typer.Option(
        False, "--auto-approve", "-y", help="Approve CONFIRM-level actions without interactive prompts."
    ),
) -> None:
    """Run the staged research state machine with SQLite checkpointing and budget protection."""
    paths, cfg = _require_workspace()
    target_phases = [p.strip() for p in phases.split(",") if p.strip()]
    if ppt and "ppt" not in target_phases:
        target_phases.append("ppt")
    ssh_host = ssh or cfg.execution.default_ssh_host
    target = f"ssh:{ssh_host}" if ssh_host else "local"

    print_banner("Starting labclaw Research Run", f"Phases: {' -> '.join(target_phases)} | Target: {target}")
    with Database(paths.db_path) as db:
        repo = Repository(db)
        try:
            sm = build_state_machine(
                repo=repo,
                paths=paths,
                config=cfg,
                auto_approve=auto_approve or cfg.execution.auto_approve,
                confirmer=_interactive_confirmer,
                on_event=_log_event,
            )
        except LabClawError as exc:
            print_error(str(exc))
            raise typer.Exit(1) from exc

        outcome = sm.start_run(
            goal=goal,
            target_phases=target_phases,
            execution_target=target,
            max_budget_usd=max_budget or cfg.default_max_budget_usd,
            max_steps=max_steps or cfg.default_max_steps,
            config_snapshot=cfg.model_dump(mode="json"),
        )
        _render_outcome(outcome)


@app.command("resume")
def cmd_resume(
    run_id: str | None = typer.Argument(None, help="Optional run_id (defaults to latest resumable run)."),
    max_budget: float | None = typer.Option(
        None, "--max-budget", help="Raise USD budget ceiling before resuming a PAUSED_BUDGET run."
    ),
    max_steps: int | None = typer.Option(None, "--max-steps", help="Raise step ceiling before resuming."),
    retry_failed: bool = typer.Option(False, "--retry-failed", help="Allow resuming a run in `failed` state."),
    skip_phase: bool = typer.Option(
        False,
        "--skip-phase",
        help="Skip the current stuck phase and advance directly to the next phase (e.g. analyze -> ppt).",
    ),
    auto_approve: bool = typer.Option(
        False, "--auto-approve", "-y", help="Approve CONFIRM-level actions without interactive prompts."
    ),
) -> None:
    """Resume from lid-close sleep, network drop, detached SSH job, budget pause, or step limit."""
    paths, cfg = _require_workspace()
    with Database(paths.db_path) as db:
        repo = Repository(db)
        try:
            sm = build_state_machine(
                repo=repo,
                paths=paths,
                config=cfg,
                auto_approve=auto_approve or cfg.execution.auto_approve,
                confirmer=_interactive_confirmer,
                on_event=_log_event,
            )
            outcome = sm.resume_run(
                run_id,
                new_max_budget_usd=max_budget,
                new_max_steps=max_steps,
                retry_failed=retry_failed,
                skip_phase=skip_phase,
            )
        except (LabClawError, ValueError) as exc:
            print_error(str(exc))
            raise typer.Exit(1) from exc
        _render_outcome(outcome)


@app.command("ppt")
def cmd_ppt(
    days: int | None = typer.Option(None, "--days", "-d", help="Aggregate records from the past N days (default 7)."),
    lang: str | None = typer.Option(None, "--lang", "-l", help="Slide language: zh or en."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Output .pptx file path."),
    template: Path | None = typer.Option(None, "--template", "-t", help="Optional custom .pptx slide master."),
    no_llm: bool = typer.Option(
        False, "--no-llm", help="Render deterministically from SQLite evidence with zero LLM spend."
    ),
) -> None:
    """One-click academic group-meeting PPTX from the past week's verified papers, figures, and failures."""
    paths, cfg = _require_workspace()
    n_days = days or cfg.ppt.default_days
    chosen_lang = "en" if (lang or cfg.ppt.default_lang).lower() == "en" else "zh"

    with Database(paths.db_path) as db:
        repo = Repository(db)
        bundle = aggregate_weekly_evidence(repo, paths, cfg, days=n_days)

        llm = None
        if not no_llm:
            try:
                llm = build_llm_client(cfg.strong_model)
            except LabClawError as exc:
                print_warning(f"{exc} Falling back to --no-llm deterministic academic template.")

        deck, warnings = plan_deck_spec(
            bundle,
            repo,
            llm=llm,
            lang=chosen_lang,
            use_llm=(llm is not None and not no_llm),
        )
        for w in warnings:
            print_warning(w)

        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M")
        out_path = (output or (paths.reports_dir / f"group_meeting_{stamp}.pptx")).resolve()
        tpl_path = template or (Path(cfg.ppt.template_path) if cfg.ppt.template_path else None)
        render_deck_to_pptx(deck, bundle, repo, out_path, template_path=tpl_path)

        try:
            rel_out = str(out_path.relative_to(paths.root))
        except ValueError:
            rel_out = str(out_path)
        repo.add_artifact(
            kind="pptx",
            path=rel_out,
            caption=f"Academic group meeting PPT ({n_days} days, {len(deck.slides)} slides)",
            mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )

    print_banner("Academic Group-Meeting PPTX Generated", str(out_path))
    print_success(
        f"Slides: {len(deck.slides)} | Papers: {bundle.kpis['verified_papers']} | "
        f"Figures: {bundle.kpis['figures']} | Failures: {bundle.kpis['failures']}"
    )


@app.command("status")
def cmd_status(
    run_id: str | None = typer.Option(None, "--run", "-r", help="Inspect a specific run ID."),
    failures: bool = typer.Option(
        False, "--failures", "-f", help="Show recorded failures and lessons learned."
    ),
    limit: int = typer.Option(10, "--limit", help="Maximum recent runs to list."),
) -> None:
    """Show workspace summary, recent runs, remote SSH jobs, and failures."""
    paths, cfg = _require_workspace()

    with Database(paths.db_path) as db:
        repo = Repository(db)
        counts = repo.summarize_workspace_counts()
        print_banner(
            f"{cfg.project_name} ({paths.root.name})",
            (
                f"Runs: {counts['runs']} | Verified Papers: {counts['verified_papers']} | "
                f"Verified Claims: {counts['claims']} | Experiments: {counts['experiments']} | "
                f"Figures: {counts['figures']} | Failures: {counts['failures']}"
            ),
        )
        if run_id:
            run = repo.get_run(run_id)
            if not run:
                print_error(f"Run '{run_id}' not found.")
                raise typer.Exit(1)
            console.print(render_runs_table([run]))
            steps = repo.list_steps(run_id)
            if steps:
                st_table = Table(title=f"Checkpointed Steps ({len(steps)})")
                st_table.add_column("Seq", justify="right")
                st_table.add_column("Phase")
                st_table.add_column("Type")
                st_table.add_column("Status")
                st_table.add_column("Tokens", justify="right")
                st_table.add_column("Cost", justify="right")
                for s in steps[-20:]:
                    st_table.add_row(
                        str(s["seq"]),
                        str(s["phase"]),
                        str(s["step_type"]),
                        str(s["status"]),
                        f"{s['prompt_tokens']}/{s['completion_tokens']}",
                        f"${s['cost_usd']:.4f}",
                    )
                console.print(st_table)
        else:
            runs = repo.list_runs(limit=limit)
            if runs:
                console.print(render_runs_table(runs))
            else:
                print_warning("No runs recorded yet. Try `labclaw lit` or `labclaw run`.")

        active_remote = repo.list_active_remote_jobs(run_id=run_id)
        if active_remote:
            rt = Table(title="Active Detached SSH Jobs")
            rt.add_column("Job ID", style="cyan")
            rt.add_column("Exp ID")
            rt.add_column("Host")
            rt.add_column("PID")
            rt.add_column("Status")
            rt.add_column("Remote Dir")
            for job in active_remote:
                rt.add_row(
                    str(job["job_id"]),
                    str(job["exp_id"]),
                    str(job["ssh_host"]),
                    str(job.get("remote_pid") or "-"),
                    str(job["status"]),
                    str(job["remote_dir"]),
                )
            console.print(rt)

        if failures:
            fail_rows = repo.list_failures(run_id=run_id)
            if fail_rows:
                console.print(render_failures_table(fail_rows))
            else:
                print_success("No failure records found.")


@config_app.command("doctor")
def cmd_config_doctor() -> None:
    """Check workspace config, BYOK env vars, and local ssh/rsync/scp availability."""
    root: Path | None = None
    try:
        root = find_workspace_root()
    except LabClawError:
        print_warning("Not inside a labclaw workspace; inspecting global/default config.")

    cfg = load_config(root)
    table = Table(title="labclaw Environment Doctor")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Detail")

    key_set = bool(os.environ.get(cfg.strong_model.api_key_env))
    table.add_row(
        "Strong model",
        "[green]OK[/green]" if key_set else "[yellow]KEY MISSING[/yellow]",
        f"{cfg.strong_model.provider}:{cfg.strong_model.model} (env={cfg.strong_model.api_key_env})",
    )
    if cfg.fast_model:
        fkey_set = bool(os.environ.get(cfg.fast_model.api_key_env))
        table.add_row(
            "Fast model",
            "[green]OK[/green]" if fkey_set else "[yellow]KEY MISSING[/yellow]",
            f"{cfg.fast_model.provider}:{cfg.fast_model.model} (env={cfg.fast_model.api_key_env})",
        )
    for binary in ("ssh", "rsync", "scp", "uv"):
        found = shutil.which(binary)
        if binary == "rsync" and not found:
            status = "[yellow]FALLBACK TO SCP[/yellow]"
        elif found:
            status = "[green]OK[/green]"
        else:
            status = "[yellow]NOT FOUND[/yellow]"
        table.add_row(f"Tool `{binary}`", status, found or "-")
    console.print(table)


@config_app.command("ssh-test")
def cmd_config_ssh_test(
    host: str = typer.Argument(..., help="SSH host alias from ~/.ssh/config."),
) -> None:
    """Test non-interactive SSH connectivity and detect local/remote rsync vs scp sync mode."""
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        print_error("Local `ssh` binary not found on PATH.")
        raise typer.Exit(1)
    cmd = [
        ssh_bin,
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=10",
        host,
        "printf 'OK:'; command -v rsync >/dev/null 2>&1 && echo rsync || echo scp",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print_error(f"SSH connection to '{host}' failed: {proc.stderr.strip()}")
        raise typer.Exit(1)
    out = proc.stdout.strip()
    local_rsync = bool(shutil.which("rsync"))
    remote_rsync = out.endswith("rsync")
    mode = "rsync" if (local_rsync and remote_rsync) else "scp (automatic fallback)"
    print_success(f"SSH host '{host}' reachable. File sync transport: {mode}")
