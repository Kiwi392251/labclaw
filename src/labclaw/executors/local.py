"""Docker-free local Python executor with isolated project venv and automatic artifact capture."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from labclaw.config import ExecutionConfig, WorkspacePaths
from labclaw.db.repository import Repository, new_id
from labclaw.executors.base import (
    ExecutionResult,
    classify_failure,
    collect_and_register_artifacts,
    has_nan_or_inf,
    load_metrics_json,
)
from labclaw.executors.safety import SafetyDecision, enforce_safety, evaluate_command_safety


class LocalVenvExecutor:
    """Executes experiment scripts locally without Docker, using isolated venv & safety guardrails."""

    def __init__(
        self,
        *,
        repo: Repository,
        paths: WorkspacePaths,
        config: ExecutionConfig,
        auto_approve: bool | None = None,
        confirmer: Callable[[SafetyDecision], bool] | None = None,
    ) -> None:
        self.repo = repo
        self.paths = paths
        self.config = config
        self.auto_approve = config.auto_approve if auto_approve is None else auto_approve
        self.confirmer = confirmer

    def resolve_python(self, *, create_venv: bool = False) -> str:
        """Select configured Python, project .labclaw/venv Python, or current interpreter."""
        if self.config.python_bin:
            return self.config.python_bin

        venv_unix = self.paths.venv_dir / "bin" / "python"
        venv_win = self.paths.venv_dir / "Scripts" / "python.exe"
        if venv_unix.is_file():
            return str(venv_unix)
        if venv_win.is_file():
            return str(venv_win)

        if create_venv:
            uv_bin = shutil.which("uv")
            if uv_bin:
                subprocess.run(
                    [uv_bin, "venv", str(self.paths.venv_dir)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            else:
                subprocess.run(
                    [sys.executable, "-m", "venv", str(self.paths.venv_dir)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            if venv_unix.is_file():
                return str(venv_unix)
            if venv_win.is_file():
                return str(venv_win)

        return sys.executable

    def run_script(
        self,
        *,
        run_id: str,
        title: str,
        script_content: str,
        hypothesis: str | None = None,
        script_args: list[str] | None = None,
        timeout_seconds: int | None = None,
        exp_id: str | None = None,
    ) -> ExecutionResult:
        """Write and execute a Python script inside `experiments/<exp_id>/`, recording all outcomes."""
        eid = exp_id or new_id("exp")
        exp_dir = (self.paths.experiments_dir / eid).resolve()
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "artifacts").mkdir(exist_ok=True)

        script_path = exp_dir / "script.py"
        script_path.write_text(script_content, encoding="utf-8")

        python_exe = self.resolve_python(create_venv=False)
        cmd = [python_exe, str(script_path.name), *(script_args or [])]

        decision = evaluate_command_safety(
            cmd,
            workspace_root=self.paths.root,
            workdir=exp_dir,
            script_content=script_content,
            is_ssh=False,
        )
        enforce_safety(decision, auto_approve=self.auto_approve, confirmer=self.confirmer)

        rel_workdir = str(exp_dir.relative_to(self.paths.root))
        self.repo.create_experiment(
            exp_id=eid,
            run_id=run_id,
            title=title,
            hypothesis=hypothesis,
            execution_target="local",
            command=" ".join(cmd),
            workdir=rel_workdir,
        )

        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUNBUFFERED"] = "1"
        env["LABCLAW_EXP_DIR"] = str(exp_dir)
        env["LABCLAW_METRICS_PATH"] = str(exp_dir / "metrics.json")

        timeout = timeout_seconds or self.config.timeout_seconds
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(exp_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            exit_code = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = 124
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(errors="replace")
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else (exc.stderr or b"").decode(errors="replace")
            stderr = f"{stderr}\n[labclaw] Experiment timed out after {timeout}s.".strip()

        (exp_dir / "stdout.log").write_text(stdout, encoding="utf-8")
        (exp_dir / "stderr.log").write_text(stderr, encoding="utf-8")

        metrics = load_metrics_json(exp_dir)
        artifact_ids, figure_paths = collect_and_register_artifacts(
            repo=self.repo,
            workspace_root=self.paths.root,
            exp_dir=exp_dir,
            run_id=run_id,
            exp_id=eid,
            title=title,
        )

        diverged = exit_code == 0 and has_nan_or_inf(metrics)
        if exit_code == 0 and not timed_out and not diverged:
            status = "completed"
            failure_id = None
            failure_category = None
        else:
            status = "timeout" if timed_out else "failed"
            failure_category, cause = classify_failure(
                exit_code=exit_code,
                stderr=stderr,
                stdout=stdout,
                timed_out=timed_out,
                metrics=metrics,
            )
            fail_rec = self.repo.add_failure(
                run_id=run_id,
                exp_id=eid,
                category=failure_category,
                summary=f"Experiment '{title}' ({eid}) {status}: {cause}",
                raw_traceback=stderr[-4000:] if stderr else stdout[-2000:],
                root_cause=cause,
            )
            failure_id = fail_rec["failure_id"]

        self.repo.update_experiment(
            eid,
            status=status,
            exit_code=exit_code,
            metrics=metrics,
            finished=True,
        )

        return ExecutionResult(
            exp_id=eid,
            status=status,
            exit_code=exit_code,
            workdir=rel_workdir,
            stdout=stdout,
            stderr=stderr,
            metrics=metrics,
            artifact_ids=artifact_ids,
            figure_paths=figure_paths,
            failure_id=failure_id,
            failure_category=failure_category,
        )

    def run_shell(
        self,
        *,
        command: str,
        workdir: Path | None = None,
        timeout_seconds: int | None = None,
    ) -> tuple[int, str, str]:
        """Run a guarded shell command (e.g. `uv pip install`) after safety & approval checks."""
        target_dir = (workdir or self.paths.root).resolve()
        decision = evaluate_command_safety(
            command,
            workspace_root=self.paths.root,
            workdir=target_dir,
            is_ssh=False,
        )
        enforce_safety(decision, auto_approve=self.auto_approve, confirmer=self.confirmer)
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(target_dir),
            capture_output=True,
            text=True,
            timeout=timeout_seconds or self.config.timeout_seconds,
        )
        return proc.returncode, proc.stdout, proc.stderr
