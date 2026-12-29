"""Multi-file Git Worktree isolated repository executor (local venv + optional SSH remote sync)."""

from __future__ import annotations

import difflib
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from labclaw.config import ExecutionConfig, WorkspacePaths
from labclaw.db.repository import Repository, new_id
from labclaw.errors import ExecutionError, SafetyBlockedError
from labclaw.executors.base import (
    FIGURE_EXTENSIONS,
    ErrorDiagnostic,
    ExecutionResult,
    classify_failure,
    collect_and_register_artifacts,
    extract_error_diagnostic,
    has_nan_or_inf,
    load_metrics_json,
    sha256_file,
)
from labclaw.executors.local import LocalVenvExecutor
from labclaw.executors.safety import enforce_safety, evaluate_command_safety
from labclaw.executors.ssh import SSHDetachedExecutor

_SKIP_COPY_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".labclaw",
    "dist",
    "build",
}

_SENSITIVE_FILENAMES = {
    ".env",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "credentials.json",
    "secrets.yaml",
    "secrets.yml",
    "secrets.toml",
}

_SHELL_OPERATORS = {"&&", "||", ";", "|", ">", ">>", "<"}


@dataclass
class WorktreeHandle:
    """Metadata describing an active isolated repository worktree for a run."""

    run_id: str
    source_repo: Path
    worktree_dir: Path
    mode: str  # "git_worktree" | "isolated_copy"
    base_commit: str = ""


def _is_sensitive_path(rel_path: Path) -> bool:
    for part in rel_path.parts:
        pl = part.lower()
        if pl == ".git" or pl in _SENSITIVE_FILENAMES or pl.startswith(".env.") or pl.endswith((".pem", ".key", ".p12", ".pfx")):
            return True
    return False


def _resolve_safe_repo_path(wt_dir: Path, rel_path: str) -> Path:
    """Confine any file access strictly within `wt_dir` and block secrets/.git internals."""
    raw = str(rel_path or "").strip()
    if not raw:
        raise SafetyBlockedError(
            command=f"repo_path({rel_path!r})",
            reason="Empty path is not allowed.",
            level="BLOCKED",
        )
    wt_resolved = wt_dir.resolve()
    candidate = (wt_resolved / raw).resolve()
    try:
        rel = candidate.relative_to(wt_resolved)
    except ValueError as exc:
        raise SafetyBlockedError(
            command=f"repo_path({rel_path!r})",
            reason=f"Path '{rel_path}' escapes isolated worktree '{wt_resolved}'.",
            level="BLOCKED",
        ) from exc
    if _is_sensitive_path(rel):
        raise SafetyBlockedError(
            command=f"repo_path({rel_path!r})",
            reason=f"Accessing sensitive or internal file '{rel}' is blocked.",
            level="BLOCKED",
        )
    return candidate


class RepoWorkspaceExecutor:
    """Edits & runs experiments inside an isolated Git Worktree without touching the user's repo."""

    def __init__(
        self,
        *,
        repo: Repository,
        paths: WorkspacePaths,
        config: ExecutionConfig,
        local_executor: LocalVenvExecutor,
        ssh_executor: SSHDetachedExecutor | None = None,
    ) -> None:
        self.repo = repo
        self.paths = paths
        self.config = config
        self.local_executor = local_executor
        self.ssh_executor = ssh_executor

    def _worktree_path(self, run_id: str) -> Path:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id)
        return (self.paths.state_dir / "worktrees" / safe_id).resolve()

    def prepare_worktree(self, run_id: str, source_repo: Path) -> WorktreeHandle:
        """Create or reuse an isolated Git worktree (or clean isolated copy for non-Git dirs)."""
        src = source_repo.resolve()
        if not src.is_dir():
            raise ExecutionError(f"Repository directory does not exist: {src}")

        wt_dir = self._worktree_path(run_id)
        wt_dir.parent.mkdir(parents=True, exist_ok=True)

        # Reuse existing worktree on `labclaw resume` so intermediate edits persist!
        if wt_dir.is_dir() and any(wt_dir.iterdir()):
            head_proc = subprocess.run(
                ["git", "-C", str(wt_dir), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
            )
            base_commit = head_proc.stdout.strip() if head_proc.returncode == 0 else ""
            mode = "git_worktree" if (wt_dir / ".git").is_file() else "isolated_copy"
            return WorktreeHandle(
                run_id=run_id,
                source_repo=src,
                worktree_dir=wt_dir,
                mode=mode,
                base_commit=base_commit,
            )

        # Try Git worktree isolation first (zero pollution of user's working tree)
        if shutil.which("git"):
            top_proc = subprocess.run(
                ["git", "-C", str(src), "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
            )
            head_proc = subprocess.run(
                ["git", "-C", str(src), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
            )
            if top_proc.returncode == 0 and head_proc.returncode == 0 and head_proc.stdout.strip():
                add_proc = subprocess.run(
                    ["git", "-C", str(src), "worktree", "add", "--detach", str(wt_dir), "HEAD"],
                    capture_output=True,
                    text=True,
                )
                if add_proc.returncode == 0 and wt_dir.is_dir():
                    return WorktreeHandle(
                        run_id=run_id,
                        source_repo=src,
                        worktree_dir=wt_dir,
                        mode="git_worktree",
                        base_commit=head_proc.stdout.strip(),
                    )

        # Fallback for non-Git directories: clean isolated copy excluding secrets & build artifacts
        def _ignore(directory: str, names: list[str]) -> set[str]:
            ignored: set[str] = set()
            for name in names:
                nl = name.lower()
                if (
                    name in _SKIP_COPY_DIRS
                    or nl in _SENSITIVE_FILENAMES
                    or nl.startswith(".env.")
                    or nl.endswith((".pem", ".key", ".p12", ".pfx"))
                ):
                    ignored.add(name)
            return ignored

        if wt_dir.exists():
            shutil.rmtree(wt_dir, ignore_errors=True)
        shutil.copytree(src, wt_dir, ignore=_ignore)

        base_commit = ""
        if shutil.which("git"):
            git_env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "labclaw",
                "GIT_AUTHOR_EMAIL": "labclaw@local",
                "GIT_COMMITTER_NAME": "labclaw",
                "GIT_COMMITTER_EMAIL": "labclaw@local",
            }
            subprocess.run(["git", "-C", str(wt_dir), "init", "-q"], capture_output=True, env=git_env)
            subprocess.run(["git", "-C", str(wt_dir), "add", "-A"], capture_output=True, env=git_env)
            subprocess.run(
                ["git", "-C", str(wt_dir), "commit", "-q", "-m", "labclaw base snapshot"],
                capture_output=True,
                env=git_env,
            )
            hp = subprocess.run(
                ["git", "-C", str(wt_dir), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
            )
            if hp.returncode == 0:
                base_commit = hp.stdout.strip()

        return WorktreeHandle(
            run_id=run_id,
            source_repo=src,
            worktree_dir=wt_dir,
            mode="isolated_copy",
            base_commit=base_commit,
        )

    def cleanup_worktree(self, handle: WorktreeHandle) -> None:
        """Detach and remove a temporary worktree cleanly."""
        if handle.mode == "git_worktree" and shutil.which("git"):
            subprocess.run(
                ["git", "-C", str(handle.source_repo), "worktree", "remove", "--force", str(handle.worktree_dir)],
                capture_output=True,
                text=True,
            )
        if handle.worktree_dir.exists():
            shutil.rmtree(handle.worktree_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Guarded Multi-File Read / Search / Patch Tools
    # ------------------------------------------------------------------
    def list_files(self, wt_dir: Path, *, subdir: str = ".", max_files: int = 200) -> list[str]:
        base = wt_dir.resolve() if subdir in {"", "."} else _resolve_safe_repo_path(wt_dir, subdir)
        if not base.is_dir():
            return []
        out: list[str] = []
        wt_res = wt_dir.resolve()
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_COPY_DIRS and not d.startswith(".git"))
            for fname in sorted(files):
                fpath = Path(root) / fname
                rel = fpath.relative_to(wt_res)
                if _is_sensitive_path(rel):
                    continue
                out.append(str(rel))
                if len(out) >= max_files:
                    return out
        return out

    def search_files(
        self,
        wt_dir: Path,
        pattern: str,
        *,
        glob: str = "*.py",
        max_hits: int = 40,
    ) -> list[dict[str, Any]]:
        """Pure-Python safe regex/substring search strictly inside `wt_dir`."""
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))

        hits: list[dict[str, Any]] = []
        wt_res = wt_dir.resolve()
        for rel_str in self.list_files(wt_res, max_files=600):
            rel_p = Path(rel_str)
            if glob and not rel_p.match(glob) and not rel_p.name.endswith(glob.lstrip("*")):
                continue
            full = wt_res / rel_p
            try:
                if full.stat().st_size > 512_000:
                    continue
                lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for idx, line in enumerate(lines, start=1):
                if rx.search(line):
                    hits.append({"file": rel_str, "line": idx, "text": line[:180]})
                    if len(hits) >= max_hits:
                        return hits
        return hits

    def read_file(
        self,
        wt_dir: Path,
        rel_path: str,
        *,
        start_line: int = 1,
        end_line: int = 220,
    ) -> dict[str, Any]:
        target = _resolve_safe_repo_path(wt_dir, rel_path)
        if not target.is_file():
            return {"ok": False, "error": f"File not found: {rel_path}"}
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, start_line)
        e = min(len(lines), max(s, end_line))
        numbered = "\n".join(f"{idx:4d}: {lines[idx - 1]}" for idx in range(s, e + 1))
        return {
            "ok": True,
            "file": rel_path,
            "start_line": s,
            "end_line": e,
            "total_lines": len(lines),
            "content": numbered[:12000],
        }

    def apply_patch(
        self,
        wt_dir: Path,
        rel_path: str,
        *,
        old_text: str,
        new_text: str,
    ) -> dict[str, Any]:
        """Safely edit an existing file (exact match replace) or create a new file inside `wt_dir`."""
        target = _resolve_safe_repo_path(wt_dir, rel_path)

        if not old_text:
            # Creating a new file (or overwriting only if explicitly empty/non-existent)
            if target.exists() and target.read_text(encoding="utf-8", errors="replace").strip():
                return {
                    "ok": False,
                    "error": (
                        f"File '{rel_path}' already exists. Provide non-empty `old_text` "
                        "matching the exact block to replace."
                    ),
                }
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(new_text, encoding="utf-8")
            diff_preview = "".join(
                difflib.unified_diff(
                    [],
                    new_text.splitlines(keepends=True),
                    fromfile="/dev/null",
                    tofile=f"b/{rel_path}",
                )
            )
            return {"ok": True, "file": rel_path, "created": True, "diff": diff_preview[:3000]}

        if not target.is_file():
            return {"ok": False, "error": f"File not found: {rel_path}"}
        before = target.read_text(encoding="utf-8")
        occurrences = before.count(old_text)
        if occurrences == 0:
            return {
                "ok": False,
                "error": (
                    f"`old_text` not found in '{rel_path}'. Read the file first with `repo_read_file` "
                    "and copy the exact text including indentation."
                ),
            }
        if occurrences > 1:
            return {
                "ok": False,
                "error": (
                    f"`old_text` matched {occurrences} locations in '{rel_path}'. "
                    "Include a few extra surrounding lines to make the match unique."
                ),
            }

        after = before.replace(old_text, new_text, 1)
        target.write_text(after, encoding="utf-8")
        diff_preview = "".join(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
            )
        )
        return {"ok": True, "file": rel_path, "created": False, "diff": diff_preview[:3000]}

    def compute_diff(self, wt_dir: Path) -> tuple[str, str]:
        """Return (unified_patch_text, short_diff_stat) for all tracked + new text edits in `wt_dir`."""
        chunks: list[str] = []
        stat_lines: list[str] = []
        if shutil.which("git"):
            diff_proc = subprocess.run(
                ["git", "-C", str(wt_dir), "diff", "HEAD"],
                capture_output=True,
                text=True,
            )
            if diff_proc.returncode == 0 and diff_proc.stdout.strip():
                chunks.append(diff_proc.stdout.rstrip())
            stat_proc = subprocess.run(
                ["git", "-C", str(wt_dir), "diff", "--stat", "HEAD"],
                capture_output=True,
                text=True,
            )
            if stat_proc.returncode == 0 and stat_proc.stdout.strip():
                stat_lines.append(stat_proc.stdout.strip())

            # Append newly created untracked text files cleanly without mutating git index
            untracked = subprocess.run(
                ["git", "-C", str(wt_dir), "ls-files", "--others", "--exclude-standard"],
                capture_output=True,
                text=True,
            )
            if untracked.returncode == 0:
                for rel in [ln.strip() for ln in untracked.stdout.splitlines() if ln.strip()]:
                    rel_p = Path(rel)
                    if (
                        _is_sensitive_path(rel_p)
                        or rel_p.suffix.lower() in FIGURE_EXTENSIONS
                        or rel_p.suffix.lower() in {".log", ".err", ".out", ".pyc"}
                        or rel_p.name.lower() in {"metrics.json", "results.json", "stdout.log", "stderr.log"}
                    ):
                        continue
                    fpath = wt_dir / rel_p
                    try:
                        if fpath.is_file() and fpath.stat().st_size <= 200_000:
                            text = fpath.read_text(encoding="utf-8")
                            udiff = "".join(
                                difflib.unified_diff(
                                    [],
                                    text.splitlines(keepends=True),
                                    fromfile="/dev/null",
                                    tofile=f"b/{rel}",
                                )
                            )
                            if udiff:
                                chunks.append(udiff.rstrip())
                                stat_lines.append(f" {rel} (new file, +{len(text.splitlines())})")
                    except (OSError, UnicodeDecodeError):
                        continue

        full_patch = "\n\n".join(c for c in chunks if c) + ("\n" if chunks else "")
        stat_summary = "\n".join(stat_lines).strip()
        return full_patch, stat_summary

    def export_patch_artifact(
        self,
        *,
        run_id: str,
        exp_id: str,
        title: str,
        wt_dir: Path,
        exp_dir: Path,
    ) -> tuple[str | None, str]:
        """Write `experiments/<exp_id>/changes.patch` and register it in SQLite if any diff exists."""
        patch_text, diff_stat = self.compute_diff(wt_dir)
        if not patch_text.strip():
            return None, ""
        patch_file = exp_dir / "changes.patch"
        patch_file.write_text(patch_text, encoding="utf-8")
        rel = str(patch_file.resolve().relative_to(self.paths.root.resolve()))
        first_stat = diff_stat.splitlines()[-1].strip() if diff_stat else "code edits"
        self.repo.add_artifact(
            run_id=run_id,
            exp_id=exp_id,
            kind="script",
            path=rel,
            sha256=sha256_file(patch_file),
            caption=f"Git patch for {title} ({first_stat[:60]})",
            mime_type="text/x-diff",
        )
        return rel, diff_stat

    # ------------------------------------------------------------------
    # Guarded Repo Command Execution (Local & Detached SSH)
    # ------------------------------------------------------------------
    def _parse_command_argv(self, command: str | list[str], *, for_ssh: bool) -> list[str]:
        parts = shlex.split(command) if isinstance(command, str) else [str(x) for x in command]
        if not parts:
            raise SafetyBlockedError(command="", reason="Empty command is not allowed.", level="BLOCKED")
        for tok in parts:
            if tok in _SHELL_OPERATORS:
                raise SafetyBlockedError(
                    command=" ".join(parts),
                    reason=(
                        f"Shell operator '{tok}' is not permitted in repo_run_command. "
                        "Pass a single direct command such as `python train.py --lr 3e-4` or `pytest -q`."
                    ),
                    level="BLOCKED",
                )
        if not for_ssh:
            exe = parts[0].lower()
            if exe in {"python", "python3"}:
                parts = [self.local_executor.resolve_python(create_venv=False), *parts[1:]]
            elif exe in {"pytest", "py.test"}:
                parts = [self.local_executor.resolve_python(create_venv=False), "-m", "pytest", *parts[1:]]
        return parts

    def run_repo_command(
        self,
        *,
        run_id: str,
        wt_dir: Path,
        title: str,
        command: str | list[str],
        hypothesis: str | None = None,
        ssh_host: str | None = None,
        timeout_seconds: int | None = None,
        exp_id: str | None = None,
    ) -> tuple[ExecutionResult, str | None, str]:
        """Run a command inside isolated `wt_dir` (locally or synced to SSH), archiving artifacts & changes.patch."""
        eid = exp_id or new_id("exp")
        exp_dir = (self.paths.experiments_dir / eid).resolve()
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "artifacts").mkdir(exist_ok=True)

        argv = self._parse_command_argv(command, for_ssh=bool(ssh_host))

        if ssh_host:
            if self.ssh_executor is None:
                raise ExecutionError("SSH executor is not configured.")
            job = self.ssh_executor.submit_repo_command(
                run_id=run_id,
                ssh_host=ssh_host,
                title=title,
                worktree_dir=wt_dir,
                command_parts=argv,
                hypothesis=hypothesis,
                exp_id=eid,
            )
            res = self.ssh_executor.wait_and_sync(job)
            patch_rel, diff_stat = self.export_patch_artifact(
                run_id=run_id, exp_id=eid, title=title, wt_dir=wt_dir, exp_dir=exp_dir
            )
            return res, patch_rel, diff_stat

        decision = evaluate_command_safety(
            argv,
            workspace_root=self.paths.root,
            workdir=wt_dir,
            is_ssh=False,
        )
        enforce_safety(
            decision,
            auto_approve=self.local_executor.auto_approve,
            confirmer=self.local_executor.confirmer,
        )

        rel_workdir = str(exp_dir.relative_to(self.paths.root))
        self.repo.create_experiment(
            exp_id=eid,
            run_id=run_id,
            title=title,
            hypothesis=hypothesis,
            execution_target="local:repo",
            command=" ".join(argv),
            workdir=rel_workdir,
        )

        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUNBUFFERED"] = "1"
        env["LABCLAW_EXP_DIR"] = str(exp_dir)
        env["LABCLAW_METRICS_PATH"] = str(exp_dir / "metrics.json")
        env["LABCLAW_REPO_DIR"] = str(wt_dir)

        t_start = time.time() - 0.5
        timeout = timeout_seconds or self.config.timeout_seconds
        timed_out = False
        try:
            proc = subprocess.run(
                argv,
                cwd=str(wt_dir),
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
            stderr = f"{stderr}\n[labclaw] Repo experiment timed out after {timeout}s.".strip()

        (exp_dir / "stdout.log").write_text(stdout, encoding="utf-8")
        (exp_dir / "stderr.log").write_text(stderr, encoding="utf-8")

        # Harvest any freshly generated metrics.json / figures written inside the worktree
        self._harvest_worktree_outputs(wt_dir, exp_dir, since_ts=t_start)
        patch_rel, diff_stat = self.export_patch_artifact(
            run_id=run_id, exp_id=eid, title=title, wt_dir=wt_dir, exp_dir=exp_dir
        )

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
            diag = extract_error_diagnostic(stderr=stderr, stdout=stdout, repo_root=wt_dir)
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
                summary=f"Repo experiment '{title}' ({eid}) {status}: {cause}",
                raw_traceback=raw_tb,
                root_cause=cause,
            )
            failure_id = fail_rec["failure_id"]

        summary_note = (
            f"Patch: {patch_rel}" if patch_rel else ""
        )
        self.repo.update_experiment(
            eid,
            status=status,
            exit_code=exit_code,
            metrics=metrics,
            summary=summary_note or None,
            finished=True,
        )

        return (
            ExecutionResult(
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
            ),
            patch_rel,
            diff_stat,
        )

    def _harvest_worktree_outputs(self, wt_dir: Path, exp_dir: Path, *, since_ts: float) -> None:
        """Copy newly created metrics.json / PNG figures inside `wt_dir` into `exp_dir`."""
        metrics_dst = exp_dir / "metrics.json"
        artifacts_dst = exp_dir / "artifacts"
        for root, dirs, files in os.walk(wt_dir):
            dirs[:] = [d for d in dirs if d not in _SKIP_COPY_DIRS and not d.startswith(".git")]
            for fname in files:
                fpath = Path(root) / fname
                try:
                    if fpath.stat().st_mtime < since_ts:
                        continue
                except OSError:
                    continue
                fl = fname.lower()
                if not metrics_dst.is_file() and fl in {"metrics.json", "results.json"}:
                    shutil.copy2(fpath, metrics_dst)
                elif fpath.suffix.lower() in FIGURE_EXTENSIONS:
                    dst = artifacts_dst / fname
                    if dst.exists():
                        dst = artifacts_dst / f"{fpath.parent.name}_{fname}"
                    shutil.copy2(fpath, dst)
