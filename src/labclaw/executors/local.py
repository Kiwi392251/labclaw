"""Docker-free local Python executor with isolated project venv and automatic artifact capture."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from labclaw.config import ExecutionConfig, WorkspacePaths
from labclaw.db.repository import Repository, new_id
from labclaw.errors import SafetyBlockedError
from labclaw.executors.base import (
    ErrorDiagnostic,
    ExecutionResult,
    classify_failure,
    collect_and_register_artifacts,
    extract_error_diagnostic,
    has_nan_or_inf,
    load_metrics_json,
)
from labclaw.executors.safety import SafetyDecision, enforce_safety, evaluate_command_safety

DEFAULT_PROBE_PACKAGES: tuple[str, ...] = (
    "numpy",
    "matplotlib",
    "scipy",
    "pandas",
    "PIL",
    "sklearn",
    "torch",
)

MAX_PACKAGES_PER_INSTALL = 10

# Strict allowlist for PyPI package specifiers (name, optional [extras], optional PEP-440 version bounds).
# Rejects flags (-...), URLs (http/git+), local paths (/, \), shell metacharacters, and whitespace.
SAFE_PACKAGE_SPEC_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,100}"
    r"(?:\[[A-Za-z0-9,._-]+\])?"
    r"(?:(?:==|!=|<=|>=|~=|<|>)[A-Za-z0-9.*+_-]+"
    r"(?:,(?:==|!=|<=|>=|~=|<|>)[A-Za-z0-9.*+_-]+)*)?$"
)


def validate_package_specs(packages: list[str]) -> list[str]:
    """Validate PyPI package specs strictly; raise SafetyBlockedError(BLOCKED) on unsafe input."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in packages:
        spec = str(raw).strip()
        if not spec or ".." in spec or not SAFE_PACKAGE_SPEC_RE.match(spec):
            raise SafetyBlockedError(
                command=f"install_packages({spec!r})",
                reason=(
                    f"Unsafe or unsupported package specifier {spec!r}. "
                    "Only standard PyPI package names (with optional version bounds) are allowed; "
                    "flags, URLs, local paths, and shell characters are blocked."
                ),
                level="BLOCKED",
            )
        key = spec.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(spec)
    if not cleaned:
        raise SafetyBlockedError(
            command="install_packages([])",
            reason="At least one valid PyPI package name is required.",
            level="BLOCKED",
        )
    if len(cleaned) > MAX_PACKAGES_PER_INSTALL:
        raise SafetyBlockedError(
            command=f"install_packages({len(cleaned)} packages)",
            reason=f"Too many packages requested in a single call (max {MAX_PACKAGES_PER_INSTALL}).",
            level="BLOCKED",
        )
    return cleaned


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

    def _has_project_venv(self) -> bool:
        return (self.paths.venv_dir / "bin" / "python").is_file() or (
            self.paths.venv_dir / "Scripts" / "python.exe"
        ).is_file()

    def _planned_install_python(self) -> str:
        """Compute target Python path for package install without creating `.labclaw/venv` prematurely."""
        if self.config.python_bin:
            return self.config.python_bin
        venv_unix = self.paths.venv_dir / "bin" / "python"
        venv_win = self.paths.venv_dir / "Scripts" / "python.exe"
        if venv_unix.is_file():
            return str(venv_unix)
        if venv_win.is_file():
            return str(venv_win)
        return str(venv_win if os.name == "nt" else venv_unix)

    def probe_available_packages(
        self,
        candidates: tuple[str, ...] = DEFAULT_PROBE_PACKAGES,
    ) -> dict[str, bool]:
        """Fast pre-flight check of which scientific Python modules are importable in the active interpreter."""
        python_exe = self.resolve_python(create_venv=False)
        probe_code = (
            "import importlib.util, json, sys; "
            "names = sys.argv[1:]; "
            "print(json.dumps({n: importlib.util.find_spec(n) is not None for n in names}))"
        )
        try:
            proc = subprocess.run(
                [python_exe, "-c", probe_code, *candidates],
                cwd=str(self.paths.root),
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout.strip().splitlines()[-1])
                if isinstance(parsed, dict):
                    return {name: bool(parsed.get(name, False)) for name in candidates}
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            pass
        return {name: False for name in candidates}

    def install_packages(
        self,
        packages: list[str],
        *,
        timeout_seconds: int = 180,
    ) -> dict[str, Any]:
        """Safely install PyPI packages into the isolated project `.labclaw/venv` (never shell=True)."""
        validated = validate_package_specs(packages)
        uv_bin = shutil.which("uv")
        planned_py = self._planned_install_python()

        def _build_cmd(target_py: str) -> list[str]:
            if uv_bin:
                return [uv_bin, "pip", "install", "--python", target_py, *validated]
            return [target_py, "-m", "pip", "install", *validated]

        preview_cmd = _build_cmd(planned_py)
        decision = evaluate_command_safety(
            preview_cmd,
            workspace_root=self.paths.root,
            workdir=self.paths.root,
            is_ssh=False,
        )
        enforce_safety(decision, auto_approve=self.auto_approve, confirmer=self.confirmer)

        # Only bootstrap `.labclaw/venv` after confirmation passes so rejected calls leave zero side effects.
        venv_existed_before = self._has_project_venv()
        try:
            python_exe = self.resolve_python(create_venv=True)
        except (OSError, subprocess.SubprocessError) as exc:
            if not venv_existed_before and not self.config.python_bin:
                shutil.rmtree(self.paths.venv_dir, ignore_errors=True)
            return {
                "ok": False,
                "packages": validated,
                "error": f"Failed to initialize isolated project venv: {exc}",
                "available_packages": self.probe_available_packages(),
            }

        cmd = _build_cmd(python_exe)
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.paths.root),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            ok = proc.returncode == 0
            exit_code = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            ok = False
            exit_code = 124
            stdout = (
                (exc.stdout or "")
                if isinstance(exc.stdout, str)
                else (exc.stdout or b"").decode(errors="replace")
            )
            stderr = (
                (exc.stderr or "")
                if isinstance(exc.stderr, str)
                else (exc.stderr or b"").decode(errors="replace")
            )
            stderr = f"{stderr}\n[labclaw] Package installation timed out after {timeout_seconds}s.".strip()
        except OSError as exc:
            ok = False
            exit_code = 1
            stdout = ""
            stderr = str(exc)

        if not ok and not venv_existed_before and not self.config.python_bin:
            # Roll back freshly-created empty venv so fallback execution keeps access to labclaw's Python (e.g. PIL).
            shutil.rmtree(self.paths.venv_dir, ignore_errors=True)

        return {
            "ok": ok,
            "exit_code": exit_code,
            "python": python_exe if ok else self.resolve_python(create_venv=False),
            "installed": validated if ok else [],
            "stdout_tail": stdout[-1000:],
            "stderr_tail": stderr[-1000:],
            "available_packages": self.probe_available_packages(),
        }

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
        diag: ErrorDiagnostic | None = None
        if exit_code == 0 and not timed_out and not diverged:
            status = "completed"
            failure_id = None
            failure_category = None
        else:
            status = "timeout" if timed_out else "failed"
            diag = extract_error_diagnostic(stderr=stderr, stdout=stdout, script_path=script_path)
            failure_category, cause = classify_failure(
                exit_code=exit_code,
                stderr=stderr,
                stdout=stdout,
                timed_out=timed_out,
                metrics=metrics,
                diagnostic=diag,
            )
            raw_tb = diag.traceback_excerpt or (
                stderr.strip()[-6000:] if stderr.strip() else stdout.strip()[-3000:]
            )
            fail_rec = self.repo.add_failure(
                run_id=run_id,
                exp_id=eid,
                category=failure_category,
                summary=f"Experiment '{title}' ({eid}) {status}: {cause}",
                raw_traceback=raw_tb,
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
            error_headline=diag.headline if diag else None,
            failing_line=diag.failing_line if diag else None,
            code_context=diag.code_context if diag else "",
            missing_module=diag.missing_module if diag else None,
            suggested_package=diag.suggested_package if diag else None,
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
