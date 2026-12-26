"""Rich terminal UI helpers for labclaw CLI."""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

console = Console()
err_console = Console(stderr=True)


def print_banner(title: str, subtitle: str = "") -> None:
    body = f"[bold cyan]{title}[/bold cyan]"
    if subtitle:
        body += f"\n[dim]{subtitle}[/dim]"
    console.print(Panel(body, border_style="blue", expand=False))


def print_success(message: str) -> None:
    console.print(f"[bold green]✓[/bold green] {message}")


def print_warning(message: str) -> None:
    console.print(f"[bold yellow]![/bold yellow] {escape(message)}")


def print_error(message: str) -> None:
    err_console.print(f"[bold red]✗[/bold red] {escape(message)}")


def print_budget_pause(run_id: str, spent_usd: float, max_budget_usd: float) -> None:
    console.print(
        Panel(
            f"[bold yellow]Budget Circuit-Breaker Triggered[/bold yellow]\n"
            f"Run: [cyan]{run_id}[/cyan]\n"
            f"Spent: [bold]${spent_usd:.4f}[/bold] / Limit: [bold]${max_budget_usd:.4f}[/bold]\n\n"
            f"All completed steps have been safely checkpointed to SQLite.\n"
            f"Resume with zero wasted work:\n"
            f"  [bold green]labclaw resume {run_id} --max-budget {max_budget_usd * 2:.2f}[/bold green]",
            border_style="yellow",
            title="PAUSED_BUDGET",
        )
    )


def print_step_pause(
    run_id: str, current_phase: str, current_step: int, max_steps: int, spent_usd: float
) -> None:
    suggested = max(max_steps + 20, current_step + 20)
    console.print(
        Panel(
            f"[bold yellow]Step Limit Reached[/bold yellow]\n"
            f"Run: [cyan]{run_id}[/cyan] (phase: [bold]{current_phase}[/bold])\n"
            f"Steps: [bold]{current_step} / {max_steps}[/bold] | Spent: [bold]${spent_usd:.4f}[/bold]\n\n"
            f"All completed steps and verified artifacts remain saved in SQLite.\n"
            f"Option 1 — Grant more steps and continue this phase:\n"
            f"  [bold green]labclaw resume {run_id} --max-steps {suggested}[/bold green]\n"
            f"Option 2 — Skip '{current_phase}' and proceed straight to analyze/PPT:\n"
            f"  [bold cyan]labclaw resume {run_id} --skip-phase[/bold cyan]",
            border_style="yellow",
            title="PAUSED_STEPS",
        )
    )


def print_network_pause(run_id: str, reason: str, waiting_remote: bool = False) -> None:
    title = "WAITING_REMOTE" if waiting_remote else "PAUSED_NETWORK"
    extra = (
        "Your detached remote SSH job continues running on the server.\n"
        if waiting_remote
        else "All completed LLM/tool steps remain saved in SQLite.\n"
    )
    console.print(
        Panel(
            f"[bold cyan]Execution Paused Safely[/bold cyan]\n"
            f"Run: [cyan]{run_id}[/cyan]\n"
            f"Reason: {reason}\n\n"
            f"{extra}"
            f"Reconnect and resume anytime:\n"
            f"  [bold green]labclaw resume {run_id}[/bold green]",
            border_style="cyan",
            title=title,
        )
    )


def render_runs_table(runs: list[dict[str, Any]]) -> Table:
    table = Table(title="Recent Research Runs", show_lines=False)
    table.add_column("Run ID", style="cyan", no_wrap=True)
    table.add_column("Status", style="bold")
    table.add_column("Phase")
    table.add_column("Target")
    table.add_column("Step", justify="right")
    table.add_column("Cost / Cap", justify="right")
    table.add_column("Goal")

    status_colors = {
        "completed": "green",
        "running": "blue",
        "waiting_remote": "cyan",
        "paused_budget": "yellow",
        "paused_steps": "yellow",
        "paused_network": "yellow",
        "paused_user": "magenta",
        "failed": "red",
    }
    for r in runs:
        st = str(r["status"])
        color = status_colors.get(st, "white")
        goal = str(r["goal"])
        if len(goal) > 48:
            goal = goal[:45] + "..."
        table.add_row(
            str(r["run_id"]),
            f"[{color}]{st}[/{color}]",
            str(r["current_phase"]),
            str(r["execution_target"]),
            f"{r['current_step']}/{r['max_steps']}",
            f"${r['spent_usd']:.4f} / ${r['max_budget_usd']:.2f}",
            goal,
        )
    return table


def render_failures_table(failures: list[dict[str, Any]]) -> Table:
    table = Table(title="Recorded Failures & Lessons Learned", show_lines=True)
    table.add_column("ID", style="dim", no_wrap=True)
    table.add_column("Category", style="red")
    table.add_column("Summary")
    table.add_column("Root Cause")
    table.add_column("Lesson Learned", style="green")
    for f in failures:
        table.add_row(
            escape(str(f["failure_id"])),
            escape(str(f["category"])),
            escape(str(f["summary"])[:140]),
            escape(str(f.get("root_cause") or "-")[:140]),
            escape(str(f.get("lesson_learned") or "-")[:120]),
        )
    return table
