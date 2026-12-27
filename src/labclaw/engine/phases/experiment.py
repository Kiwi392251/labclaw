"""Experiment phase handler: run local or detached SSH scripts, self-debug errors, and log failures."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from labclaw.config import ProjectConfig
from labclaw.db.repository import Repository
from labclaw.engine.agent_loop import ResumableAgentLoop
from labclaw.engine.state_machine import PhaseHandler
from labclaw.engine.tools import ToolRegistry
from labclaw.executors.local import LocalVenvExecutor
from labclaw.executors.repo import RepoWorkspaceExecutor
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
        is_ssh = target.startswith("ssh:")
        ssh_host = target.split(":", 1)[1] if is_ssh else None
        snapshot = run_state.get("config_snapshot") or {}
        raw_repo_path = str(snapshot.get("repo_path") or "").strip()
        default_repo_cmd = str(snapshot.get("repo_cmd") or "").strip()
        repo_mode = bool(raw_repo_path)

        registry = ToolRegistry()
        attempts = {"count": 0}
        max_script_attempts = 4
        install_calls = {"count": 0}
        max_install_calls = 2

        def _tool_install_packages(args: dict[str, Any]) -> dict[str, Any]:
            if is_ssh:
                return {
                    "ok": False,
                    "error": (
                        "Remote SSH package installation is disabled for safety; "
                        "use packages pre-installed on the remote host or pure Python."
                    ),
                }
            if install_calls["count"] >= max_install_calls:
                return {
                    "ok": False,
                    "error": (
                        f"Reached maximum {max_install_calls} package installation attempts in this phase. "
                        "Proceed with currently available packages or pure Python."
                    ),
                }
            raw_packages = args.get("packages")
            if not isinstance(raw_packages, list) or not raw_packages:
                return {
                    "ok": False,
                    "error": "Provide a non-empty list of PyPI package names, e.g. ['numpy', 'matplotlib'].",
                }
            install_calls["count"] += 1
            return local_executor.install_packages([str(p) for p in raw_packages])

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

            payload: dict[str, Any] = {
                "exp_id": res.exp_id,
                "status": res.status,
                "exit_code": res.exit_code,
                "metrics": res.metrics,
                "figure_paths": res.figure_paths,
                "stdout_tail": res.stdout[-2500:],
                "stderr_tail": res.stderr[-4000:],
                "stderr_truncated": len(res.stderr) > 4000,
                "stdout_truncated": len(res.stdout) > 2500,
                "failure_id": res.failure_id,
                "failure_category": res.failure_category,
            }
            if res.status != "completed":
                payload["error_headline"] = res.error_headline
                payload["failing_line"] = res.failing_line
                if res.code_context:
                    payload["code_context"] = res.code_context
                if res.missing_module:
                    payload["missing_module"] = res.missing_module
                    payload["suggested_package"] = res.suggested_package
            return payload

        def _tool_list_run_experiments(args: dict[str, Any]) -> dict[str, Any]:
            exps = repo.list_experiments(run_id=run_id)
            fails_by_exp: dict[str, dict[str, Any]] = {}
            for f in repo.list_failures(run_id=run_id):
                eid = f.get("exp_id")
                if eid and eid not in fails_by_exp:
                    fails_by_exp[str(eid)] = f
            items: list[dict[str, Any]] = []
            for e in exps:
                entry: dict[str, Any] = {
                    "exp_id": e["exp_id"],
                    "title": e["title"],
                    "status": e["status"],
                    "exit_code": e.get("exit_code"),
                    "metrics": e.get("metrics"),
                }
                fail = fails_by_exp.get(str(e["exp_id"]))
                if fail is not None:
                    entry["failure_id"] = fail["failure_id"]
                    entry["failure_category"] = fail["category"]
                    entry["root_cause"] = fail.get("root_cause")
                items.append(entry)
            return {"experiments": items}

        def _tool_read_experiment_logs(args: dict[str, Any]) -> dict[str, Any]:
            eid = str(args.get("exp_id") or "").strip()
            stream = str(args.get("stream") or "stderr").strip().lower()
            if stream not in {"stderr", "stdout", "script"}:
                return {"ok": False, "error": "stream must be one of: stderr, stdout, script."}
            exp = repo.get_experiment(eid)
            if exp is None or exp.get("run_id") != run_id:
                return {"ok": False, "error": f"Experiment '{eid}' not found in current run."}
            ws_root = local_executor.paths.root.resolve()
            exp_dir = (ws_root / str(exp["workdir"])).resolve()
            try:
                exp_dir.relative_to(ws_root)
            except ValueError:
                return {"ok": False, "error": "Experiment directory escapes workspace root."}

            fname = {"stderr": "stderr.log", "stdout": "stdout.log", "script": "script.py"}[stream]
            fpath = exp_dir / fname
            if not fpath.is_file():
                return {"ok": False, "error": f"Log file '{fname}' not found for {eid}."}
            raw_text = fpath.read_text(encoding="utf-8", errors="replace")
            if stream == "script":
                text = "\n".join(f"{idx:4d}: {line}" for idx, line in enumerate(raw_text.splitlines(), start=1))
            else:
                text = raw_text
            raw_limit = args.get("tail_chars")
            try:
                limit = max(200, min(12000, int(raw_limit))) if raw_limit is not None else 8000
            except (TypeError, ValueError):
                limit = 8000
            truncated = len(text) > limit
            content = text[-limit:] if (truncated and stream != "script") else text[:limit]
            return {
                "ok": True,
                "exp_id": eid,
                "stream": stream,
                "total_chars": len(text),
                "truncated": truncated,
                "content": content,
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

        if not is_ssh:
            registry.register(
                name="install_packages",
                description=(
                    "Install standard PyPI Python packages (e.g. ['numpy', 'matplotlib', 'scipy']) "
                    "into the isolated project `.labclaw/venv` via `uv pip install` / `pip install`. "
                    "Call at most once before `run_experiment` if required packages are missing. "
                    "Only standard PyPI package names are allowed (no URLs, paths, or flags)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "packages": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "PyPI package specs to install, e.g. ['numpy', 'matplotlib'].",
                        }
                    },
                    "required": ["packages"],
                },
                handler=_tool_install_packages,
            )

        # Multi-file Git Worktree Repository Mode (`--repo`)
        repo_context = ""
        if repo_mode:
            repo_exec = RepoWorkspaceExecutor(
                repo=repo,
                paths=local_executor.paths,
                config=config.execution,
                local_executor=local_executor,
                ssh_executor=ssh_executor,
            )
            wt_handle = repo_exec.prepare_worktree(run_id, Path(raw_repo_path))
            wt_dir = wt_handle.worktree_dir
            top_files = repo_exec.list_files(wt_dir, max_files=30)
            cmd_hint = f"\nSuggested entry command: `{default_repo_cmd}`" if default_repo_cmd else ""
            repo_context = (
                f"\nRepository Mode (isolated {wt_handle.mode}, base={wt_handle.base_commit or 'snapshot'}): "
                f"source={wt_handle.source_repo.name}\n"
                f"Top repository files ({len(top_files)} shown): {top_files}{cmd_hint}"
            )

            def _tool_repo_list_files(args: dict[str, Any]) -> dict[str, Any]:
                subdir = str(args.get("subdir") or ".")
                max_f = max(1, min(300, int(args.get("max_files") or 120)))
                files = repo_exec.list_files(wt_dir, subdir=subdir, max_files=max_f)
                return {"ok": True, "subdir": subdir, "count": len(files), "files": files}

            def _tool_repo_search(args: dict[str, Any]) -> dict[str, Any]:
                pattern = str(args.get("pattern") or "")
                glob_pat = str(args.get("glob") or "*.py")
                hits = repo_exec.search_files(wt_dir, pattern, glob=glob_pat, max_hits=40)
                return {"ok": True, "pattern": pattern, "hits": hits}

            def _tool_repo_read_file(args: dict[str, Any]) -> dict[str, Any]:
                rel_p = str(args.get("path") or "")
                s_ln = int(args.get("start_line") or 1)
                e_ln = int(args.get("end_line") or 220)
                return repo_exec.read_file(wt_dir, rel_p, start_line=s_ln, end_line=e_ln)

            def _tool_repo_apply_patch(args: dict[str, Any]) -> dict[str, Any]:
                rel_p = str(args.get("path") or "")
                old_t = str(args.get("old_text") or "")
                new_t = str(args.get("new_text") or "")
                return repo_exec.apply_patch(wt_dir, rel_p, old_text=old_t, new_text=new_t)

            def _tool_repo_diff_summary(args: dict[str, Any]) -> dict[str, Any]:
                patch_text, diff_stat = repo_exec.compute_diff(wt_dir)
                return {
                    "ok": True,
                    "has_changes": bool(patch_text.strip()),
                    "diff_stat": diff_stat,
                    "diff_preview": patch_text[:4000],
                }

            def _tool_repo_run_command(args: dict[str, Any]) -> dict[str, Any]:
                if attempts["count"] >= max_script_attempts:
                    return {
                        "ok": False,
                        "retry_limit_reached": True,
                        "error": (
                            f"Reached maximum {max_script_attempts} experiment runs in this session. "
                            "Stop retrying and summarize observed metrics, diffs, and failures."
                        ),
                    }
                attempts["count"] += 1
                title = str(args.get("title") or "Repo Experiment")
                command = str(args.get("command") or default_repo_cmd or "").strip()
                if not command:
                    return {"ok": False, "error": "Provide a command to run, e.g. 'python train.py' or 'pytest -q'."}
                hypothesis = args.get("hypothesis")
                res, patch_rel, diff_stat = repo_exec.run_repo_command(
                    run_id=run_id,
                    wt_dir=wt_dir,
                    title=title,
                    command=command,
                    hypothesis=hypothesis,
                    ssh_host=ssh_host,
                )
                payload: dict[str, Any] = {
                    "exp_id": res.exp_id,
                    "status": res.status,
                    "exit_code": res.exit_code,
                    "metrics": res.metrics,
                    "figure_paths": res.figure_paths,
                    "patch_path": patch_rel,
                    "diff_stat": diff_stat,
                    "stdout_tail": res.stdout[-2500:],
                    "stderr_tail": res.stderr[-4000:],
                    "stderr_truncated": len(res.stderr) > 4000,
                    "failure_id": res.failure_id,
                    "failure_category": res.failure_category,
                }
                if res.status != "completed":
                    payload["error_headline"] = res.error_headline
                    payload["failing_line"] = res.failing_line
                    if res.code_context:
                        payload["code_context"] = res.code_context
                    if res.missing_module:
                        payload["missing_module"] = res.missing_module
                        payload["suggested_package"] = res.suggested_package
                return payload

            registry.register(
                name="repo_list_files",
                description="List files inside the isolated repository worktree.",
                parameters={
                    "type": "object",
                    "properties": {
                        "subdir": {"type": "string", "description": "Relative subdirectory (default '.')."},
                        "max_files": {"type": "integer"},
                    },
                },
                handler=_tool_repo_list_files,
            )
            registry.register(
                name="repo_search",
                description="Search text/regex patterns inside the isolated repository worktree.",
                parameters={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "glob": {"type": "string", "description": "Filename glob filter (default '*.py')."},
                    },
                    "required": ["pattern"],
                },
                handler=_tool_repo_search,
            )
            registry.register(
                name="repo_read_file",
                description="Read a line-numbered file slice inside the isolated repository worktree.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
                handler=_tool_repo_read_file,
            )
            registry.register(
                name="repo_apply_patch",
                description=(
                    "Edit an existing file (exact unique `old_text` -> `new_text`) or create a new file "
                    "(empty `old_text`) strictly inside the isolated worktree; never modifies the user's main repo."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
                handler=_tool_repo_apply_patch,
            )
            registry.register(
                name="repo_run_command",
                description=(
                    "Run a direct command (e.g. 'python train.py --lr 3e-4' or 'pytest -q') inside the "
                    "isolated worktree (locally or synced to SSH). Captures metrics.json, PNG figures, "
                    "traceback diagnostics, and archives changes.patch."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "command": {"type": "string"},
                        "hypothesis": {"type": "string"},
                    },
                    "required": ["title", "command"],
                },
                handler=_tool_repo_run_command,
            )
            registry.register(
                name="repo_diff_summary",
                description="Inspect current git diff stat and patch preview inside the isolated worktree.",
                parameters={"type": "object", "properties": {}},
                handler=_tool_repo_diff_summary,
            )

        if not repo_mode:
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
            description="Inspect experiments already completed or failed for this run, including recorded root causes.",
            parameters={"type": "object", "properties": {}},
            handler=_tool_list_run_experiments,
        )
        registry.register(
            name="read_experiment_logs",
            description=(
                "Read full stderr.log, stdout.log, or line-numbered script.py for a previous experiment "
                "in this run when debugging a failure or truncated traceback."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "exp_id": {"type": "string"},
                    "stream": {
                        "type": "string",
                        "enum": ["stderr", "stdout", "script"],
                        "description": "Which file to read (default: stderr).",
                    },
                    "tail_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (default 8000, max 12000).",
                    },
                },
                "required": ["exp_id"],
            },
            handler=_tool_read_experiment_logs,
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

        env_context = ""
        if not is_ssh:
            pkg_status = local_executor.probe_available_packages()
            installed_pkgs = [name for name, present in pkg_status.items() if present]
            missing_pkgs = [name for name, present in pkg_status.items() if not present]
            env_context = (
                "\nLocal Python pre-flight packages: "
                f"installed={installed_pkgs or ['stdlib-only']}, missing={missing_pkgs}."
            )

        install_rule = (
            "1. Check the pre-flight package list below before writing code. If you need missing "
            "scientific libraries (e.g. `numpy`, `matplotlib`, `scipy`) locally, call `install_packages` "
            "ONCE before `run_experiment` (they install into the isolated project `.labclaw/venv`). "
            "If installation fails or is not approved, fall back immediately to pure Python + `PIL` (Pillow) "
            "or stdlib without retrying broken imports.\n"
            if not is_ssh
            else "1. Use packages already available on the remote SSH host or pure Python standard library.\n"
        )

        if repo_mode:
            system_prompt = (
                "You are an autonomous research engineer experimenting inside an isolated Git worktree.\n"
                "Rules:\n"
                f"{install_rule}"
                "2. Inspect repository files with `repo_list_files` / `repo_search` / `repo_read_file` first, "
                "make targeted edits via `repo_apply_patch`, then run experiments via `repo_run_command` "
                "(save JSON metrics to `os.environ['LABCLAW_METRICS_PATH']` or `metrics.json` and PNG plots "
                "to `os.environ['LABCLAW_EXP_DIR']/artifacts/`).\n"
                "3. If a run fails, inspect `error_headline`, `failing_line`, `code_context`, and `stderr_tail` "
                "(or `read_experiment_logs`), call `record_failure_lesson`, patch the bug, and retry (up to 4 runs).\n"
                "4. Never fabricate metrics; report exact observed numbers and the archived `patch_path`."
            )
            user_prompt = (
                f"Research goal: {run_state['goal']}\n"
                f"Execution target: {target}{env_context}{repo_context}{plan_context}\n"
                "Explore the isolated worktree, execute the experiment(s), and summarize observed metrics, "
                "code diffs (`changes.patch`), artifacts, and any failures."
            )
        else:
            system_prompt = (
                "You are an autonomous computational researcher executing experiments cleanly and honestly.\n"
                "Rules:\n"
                f"{install_rule}"
                "2. Write concise, self-contained Python scripts (~60-120 lines) that save JSON metrics to "
                "`os.environ['LABCLAW_METRICS_PATH']` and raster `.png` plots to `os.environ['LABCLAW_EXP_DIR'] + '/artifacts/'` "
                "(prefer `.png` over `.svg` so figures embed cleanly in `.pptx`).\n"
                "3. If an experiment fails, inspect `error_headline`, `failing_line`, `code_context`, and `stderr_tail` "
                "(or call `read_experiment_logs` to view the full log / line-numbered `script.py`), call "
                "`record_failure_lesson` with the exact root_cause & lesson_learned, then fix the specific bug "
                "and retry (up to 4 attempts total).\n"
                "4. Never fabricate metrics; report exact observed numbers from `run_experiment`."
            )
            user_prompt = (
                f"Research goal: {run_state['goal']}\n"
                f"Execution target: {target}{env_context}{plan_context}\n"
                "Execute the experiment and summarize observed metrics, artifacts, and any failures."
            )

        loop = ResumableAgentLoop(
            repo=repo,
            run_id=run_id,
            phase="experiment",
            llm=llm,
            budget=BudgetGuard(repo, run_id, config.pricing_overrides),
            tools=registry,
            max_turns=14 if repo_mode else 10,
            on_event=on_event,
        )
        summary = loop.run(system_prompt=system_prompt, user_prompt=user_prompt)
        exps = repo.list_experiments(run_id=run_id)
        return {"summary": summary, "experiment_count": len(exps)}

    return _handle
