"""Experiment phase handler: run local or detached SSH scripts, self-debug errors, and log failures."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from labclaw.config import ProjectConfig
from labclaw.db.repository import Repository
from labclaw.engine.agent_loop import ResumableAgentLoop
from labclaw.engine.state_machine import PhaseHandler
from labclaw.engine.tools import ToolRegistry
from labclaw.executors.local import LocalVenvExecutor
from labclaw.executors.ssh import SSHDetachedExecutor
from labclaw.llm.base import LLMClient
from labclaw.llm.budget import BudgetGuard


def build_experiment_phase(
    *,
    repo: Repository,
    config: ProjectConfig,
    llm: LLMClient,
    local_executor: LocalVenvExecutor,
    ssh_executor: SSHDetachedExecutor,
    on_event: Callable[[str, dict], None] | None = None,
) -> PhaseHandler:
    def _handle(run_id: str, run_state: dict[str, Any]) -> dict[str, Any]:
        target = str(run_state.get("execution_target") or "local")
        registry = ToolRegistry()
        attempts = {"count": 0}
        max_script_attempts = 4

        def _tool_run_experiment(args: dict[str, Any]) -> dict[str, Any]:
            if attempts["count"] >= max_script_attempts:
                return {
                    "ok": False,
                    "retry_limit_reached": True,
                    "error": (
                        f"Reached maximum {max_script_attempts} experiment attempts in this session. "
                        "Stop retrying and write your final summary covering observed metrics and logged failures."
                    ),
                }
            attempts["count"] += 1
            title = str(args.get("title") or "Experiment")
            hypothesis = args.get("hypothesis")
            script_content = str(args.get("script_content") or "")
            script_args = [str(a) for a in (args.get("script_args") or [])]

            if target.startswith("ssh:"):
                ssh_host = target.split(":", 1)[1]
                job = ssh_executor.submit_script(
                    run_id=run_id,
                    ssh_host=ssh_host,
                    title=title,
                    hypothesis=hypothesis,
                    script_content=script_content,
                    script_args=script_args,
                )
                res = ssh_executor.wait_and_sync(job)
            else:
                res = local_executor.run_script(
                    run_id=run_id,
                    title=title,
                    hypothesis=hypothesis,
                    script_content=script_content,
                    script_args=script_args,
                )

            return {
                "exp_id": res.exp_id,
                "status": res.status,
                "exit_code": res.exit_code,
                "metrics": res.metrics,
                "figure_paths": res.figure_paths,
                "stdout_tail": res.stdout[-1500:],
                "stderr_tail": res.stderr[-1500:],
                "failure_id": res.failure_id,
                "failure_category": res.failure_category,
            }

        def _tool_list_run_experiments(args: dict[str, Any]) -> dict[str, Any]:
            exps = repo.list_experiments(run_id=run_id)
            return {
                "experiments": [
                    {
                        "exp_id": e["exp_id"],
                        "title": e["title"],
                        "status": e["status"],
                        "exit_code": e.get("exit_code"),
                        "metrics": e.get("metrics"),
                    }
                    for e in exps
                ]
            }

        def _tool_record_lesson(args: dict[str, Any]) -> dict[str, Any]:
            fid = str(args.get("failure_id") or "")
            root_cause = str(args.get("root_cause") or "")
            lesson = str(args.get("lesson_learned") or "")
            with repo.db.transaction() as conn:
                conn.execute(
                    "UPDATE failures SET root_cause = ?, lesson_learned = ? WHERE failure_id = ?;",
                    (root_cause, lesson, fid),
                )
            return {"ok": True, "failure_id": fid}

        registry.register(
            name="run_experiment",
            description=(
                "Write and execute a Python experiment script in an isolated experiment directory "
                "(local venv or detached SSH). Always save quantitative metrics to "
                "os.environ['LABCLAW_METRICS_PATH'] (JSON) and figures to "
                "os.environ['LABCLAW_EXP_DIR']/artifacts/*.png."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "hypothesis": {"type": "string"},
                    "script_content": {"type": "string", "description": "Complete executable Python script"},
                    "script_args": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "script_content"],
            },
            handler=_tool_run_experiment,
        )
        registry.register(
            name="list_run_experiments",
            description="Inspect experiments already completed or synced for this run.",
            parameters={"type": "object", "properties": {}},
            handler=_tool_list_run_experiments,
        )
        registry.register(
            name="record_failure_lesson",
            description="Annotate a recorded failure_id with root cause and lesson learned for group meeting review.",
            parameters={
                "type": "object",
                "properties": {
                    "failure_id": {"type": "string"},
                    "root_cause": {"type": "string"},
                    "lesson_learned": {"type": "string"},
                },
                "required": ["failure_id", "root_cause", "lesson_learned"],
            },
            handler=_tool_record_lesson,
        )

        # Pass prior plan phase output if available
        plan_step = repo.find_completed_step_by_key(run_id, "plan:phase_complete")
        plan_context = ""
        if plan_step and isinstance(plan_step.get("output"), dict):
            plan_context = f"\n\nApproved Plan:\n{plan_step['output'].get('final_content', '')[:3000]}"

        system_prompt = (
            "You are an autonomous computational researcher executing experiments cleanly and honestly.\n"
            "Rules:\n"
            "1. Write concise, self-contained Python scripts (~60-120 lines) that save JSON metrics to "
            "`os.environ['LABCLAW_METRICS_PATH']` and raster `.png` plots to `os.environ['LABCLAW_EXP_DIR'] + '/artifacts/'` "
            "(Note: `PIL` / Pillow is pre-installed for `.png` rendering if `matplotlib` is unavailable; prefer `.png` over `.svg` so figures embed in `.pptx`).\n"
            "2. If an experiment fails, analyze stderr, call `record_failure_lesson` with root_cause & lesson_learned, "
            "then fix and retry (up to 3 attempts).\n"
            "3. Never fabricate metrics; report exact observed numbers from `run_experiment`."
        )
        user_prompt = (
            f"Research goal: {run_state['goal']}\n"
            f"Execution target: {target}{plan_context}\n"
            "Execute the experiment and summarize observed metrics, artifacts, and any failures."
        )

        loop = ResumableAgentLoop(
            repo=repo,
            run_id=run_id,
            phase="experiment",
            llm=llm,
            budget=BudgetGuard(repo, run_id, config.pricing_overrides),
            tools=registry,
            max_turns=10,
            on_event=on_event,
        )
        summary = loop.run(system_prompt=system_prompt, user_prompt=user_prompt)
        exps = repo.list_experiments(run_id=run_id)
        return {"summary": summary, "experiment_count": len(exps)}

    return _handle
