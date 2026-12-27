"""Native SSH detached job executor with bidirectional rsync/scp fallback and lid-close survival."""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from labclaw.config import ExecutionConfig, WorkspacePaths
from labclaw.db.repository import Repository, new_id
from labclaw.errors import ExecutionError, NetworkInterruptedError, RemoteJobWaitingError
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

WRAPPER_TEMPLATE_PATH = Path(__file__).with_name("remote_wrapper.sh")
SSH_BASE_OPTS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=accept-new",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=3",
]


@dataclass
class RemotePollState:
    status: Literal["running", "completed", "failed"]
    pid: int | None = None
    exit_code: int | None = None
    alive: bool = False
    oom_suspected: bool = False


class SubprocessSSHTransport:
    """System ssh / rsync / scp transport (inherits ~/.ssh/config, ProxyJump, ssh-agent)."""

    def __init__(self, *, runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> None:
        self._runner = runner
        self._sync_cache: dict[str, Literal["rsync", "scp"]] = {}

    def has_local_rsync(self) -> bool:
        return bool(shutil.which("rsync"))

    def ssh_exec(self, host: str, remote_cmd: str, *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
        ssh_bin = shutil.which("ssh") or "ssh"
        cmd = [ssh_bin, *SSH_BASE_OPTS, host, remote_cmd]
        try:
            proc = self._runner(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise NetworkInterruptedError(
                f"SSH command to '{host}' timed out after {timeout}s", cause=exc
            ) from exc
        except OSError as exc:
            raise ExecutionError(f"Failed to invoke system ssh binary: {exc}") from exc

        # OpenSSH returns 255 for transport/network/DNS/connection failures
        if proc.returncode == 255:
            raise NetworkInterruptedError(
                f"SSH connection to '{host}' dropped or unreachable: {proc.stderr.strip()}"
            )
        return proc

    def choose_sync_mode(self, host: str) -> Literal["rsync", "scp"]:
        """Use rsync only when BOTH local AND remote hosts have rsync; otherwise fall back to scp."""
        if host in self._sync_cache:
            return self._sync_cache[host]
        if not self.has_local_rsync():
            self._sync_cache[host] = "scp"
            return "scp"
        proc = self.ssh_exec(host, "command -v rsync >/dev/null 2>&1 && echo YES || echo NO")
        mode: Literal["rsync", "scp"] = "rsync" if "YES" in proc.stdout else "scp"
        self._sync_cache[host] = mode
        return mode

    def upload_files(
        self,
        host: str,
        local_dir: Path,
        remote_dir: str,
        rel_files: list[str],
    ) -> Literal["rsync", "scp"]:
        """Upload explicit relative files from `local_dir` into `remote_dir` (Windows scp-safe)."""
        self.ssh_exec(host, f"mkdir -p {shlex.quote(remote_dir)}/artifacts")
        mode = self.choose_sync_mode(host)

        if mode == "rsync":
            rsync_bin = shutil.which("rsync") or "rsync"
            ssh_e = " ".join(["ssh", *SSH_BASE_OPTS])
            cmd = [
                rsync_bin,
                "-az",
                "-e",
                ssh_e,
                *rel_files,
                f"{host}:{remote_dir}/",
            ]
        else:
            # Run scp from cwd=local_dir with relative paths to avoid Windows drive-letter `C:` colons
            scp_bin = shutil.which("scp") or "scp"
            cmd = [scp_bin, *SSH_BASE_OPTS, *rel_files, f"{host}:{remote_dir}/"]

        try:
            proc = self._runner(cmd, cwd=str(local_dir), capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired as exc:
            raise NetworkInterruptedError(f"File upload to '{host}' timed out", cause=exc) from exc

        if proc.returncode != 0:
            if proc.returncode in {255, 12, 30}:
                raise NetworkInterruptedError(
                    f"Network interrupted uploading files to '{host}': {proc.stderr.strip()}"
                )
            raise ExecutionError(
                f"Failed to upload files via {mode} to '{host}': {proc.stderr.strip()}",
                exit_code=proc.returncode,
                stderr=proc.stderr,
            )
        return mode

    def upload_directory(
        self,
        host: str,
        local_dir: Path,
        remote_dir: str,
        *,
        exclude_names: tuple[str, ...] = (
            ".git",
            ".venv",
            "venv",
            "__pycache__",
            "node_modules",
            ".labclaw",
            ".env",
        ),
    ) -> Literal["rsync", "scp"]:
        """Sync an entire isolated worktree directory to `remote_dir` (rsync or stdlib tar+scp fallback)."""
        self.ssh_exec(host, f"mkdir -p {shlex.quote(remote_dir)}/artifacts")
        mode = self.choose_sync_mode(host)

        if mode == "rsync":
            rsync_bin = shutil.which("rsync") or "rsync"
            ssh_e = " ".join(["ssh", *SSH_BASE_OPTS])
            cmd = [rsync_bin, "-az", "-e", ssh_e]
            for ex in exclude_names:
                cmd.extend(["--exclude", ex])
            cmd.extend(["--exclude", ".env.*", "--exclude", "*.pem", "--exclude", "*.key"])
            cmd.extend(["./", f"{host}:{remote_dir}/"])
            try:
                proc = self._runner(cmd, cwd=str(local_dir), capture_output=True, text=True, timeout=180)
            except subprocess.TimeoutExpired as exc:
                raise NetworkInterruptedError(f"Directory rsync to '{host}' timed out", cause=exc) from exc
            if proc.returncode != 0:
                if proc.returncode in {255, 12, 30}:
                    raise NetworkInterruptedError(
                        f"Network interrupted syncing directory to '{host}': {proc.stderr.strip()}"
                    )
                raise ExecutionError(
                    f"Failed to rsync directory to '{host}': {proc.stderr.strip()}",
                    exit_code=proc.returncode,
                    stderr=proc.stderr,
                )
            return "rsync"

        # Pure-stdlib tar.gz + single scp fallback (Windows-safe, excludes secrets & venvs)
        exclude_set = set(exclude_names)
        with tempfile.TemporaryDirectory(prefix="labclaw_sync_") as tmp_dir:
            archive_name = "_labclaw_repo.tar.gz"
            archive_path = Path(tmp_dir) / archive_name

            def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
                parts = Path(info.name).parts
                for p in parts:
                    pl = p.lower()
                    if p in exclude_set or pl == ".env" or pl.startswith(".env.") or pl.endswith((".pem", ".key")):
                        return None
                return info

            with tarfile.open(archive_path, "w:gz") as tf:
                for child in sorted(local_dir.iterdir()):
                    if child.name in exclude_set or child.name.lower().startswith(".env"):
                        continue
                    tf.add(child, arcname=child.name, filter=_tar_filter)

            scp_bin = shutil.which("scp") or "scp"
            scp_cmd = [scp_bin, *SSH_BASE_OPTS, archive_name, f"{host}:{remote_dir}/{archive_name}"]
            try:
                proc = self._runner(scp_cmd, cwd=tmp_dir, capture_output=True, text=True, timeout=180)
            except subprocess.TimeoutExpired as exc:
                raise NetworkInterruptedError(f"Directory scp to '{host}' timed out", cause=exc) from exc
            if proc.returncode != 0:
                if proc.returncode == 255:
                    raise NetworkInterruptedError(f"SSH dropped during directory scp: {proc.stderr.strip()}")
                raise ExecutionError(
                    f"Failed to scp repo archive to '{host}': {proc.stderr.strip()}",
                    exit_code=proc.returncode,
                    stderr=proc.stderr,
                )

        extract_cmd = (
            f"cd {shlex.quote(remote_dir)} && "
            f"tar -xzf {archive_name} && rm -f {archive_name}"
        )
        ex_proc = self.ssh_exec(host, extract_cmd, timeout=120)
        if ex_proc.returncode != 0:
            raise ExecutionError(
                f"Failed to extract uploaded repo on '{host}': {ex_proc.stderr.strip()}",
                exit_code=ex_proc.returncode,
                stderr=ex_proc.stderr,
            )
        return "scp"

    def download_results(
        self,
        host: str,
        remote_dir: str,
        local_dir: Path,
    ) -> Literal["rsync", "scp"]:
        """Download experiment logs, metrics, and artifacts/ back to `local_dir`."""
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "artifacts").mkdir(exist_ok=True)
        mode = self.choose_sync_mode(host)

        if mode == "rsync":
            rsync_bin = shutil.which("rsync") or "rsync"
            ssh_e = " ".join(["ssh", *SSH_BASE_OPTS])
            cmd = [
                rsync_bin,
                "-az",
                "--ignore-missing-args",
                "-e",
                ssh_e,
                f"{host}:{remote_dir}/stdout.log",
                f"{host}:{remote_dir}/stderr.log",
                f"{host}:{remote_dir}/metrics.json",
                f"{host}:{remote_dir}/artifacts",
                ".",
            ]
            try:
                proc = self._runner(cmd, cwd=str(local_dir), capture_output=True, text=True, timeout=180)
            except subprocess.TimeoutExpired as exc:
                raise NetworkInterruptedError(f"rsync download from '{host}' timed out", cause=exc) from exc
            if proc.returncode not in {0, 23}:  # 23 = partial transfer when optional metrics.json missing
                if proc.returncode in {255, 12, 30}:
                    raise NetworkInterruptedError(f"Network dropped syncing from '{host}': {proc.stderr.strip()}")
                raise ExecutionError(
                    f"rsync download failed: {proc.stderr.strip()}",
                    exit_code=proc.returncode,
                    stderr=proc.stderr,
                )
            return mode

        # scp fallback: query existing result files first, then pull with cwd=local_dir & relative target `.`
        scp_bin = shutil.which("scp") or "scp"
        probe = self.ssh_exec(
            host,
            (
                f"cd {shlex.quote(remote_dir)} && "
                "for f in stdout.log stderr.log metrics.json; do [ -f \"$f\" ] && echo \"$f\"; done"
            ),
        )
        remote_files = [line.strip() for line in probe.stdout.splitlines() if line.strip()]
        for fname in remote_files:
            cmd = [scp_bin, *SSH_BASE_OPTS, f"{host}:{remote_dir}/{fname}", fname]
            proc = self._runner(cmd, cwd=str(local_dir), capture_output=True, text=True, timeout=120)
            if proc.returncode == 255:
                raise NetworkInterruptedError(f"SSH dropped during scp of {fname}: {proc.stderr.strip()}")

        # Sync artifacts directory recursively using relative destination `.` (Windows-safe)
        art_cmd = [scp_bin, "-r", *SSH_BASE_OPTS, f"{host}:{remote_dir}/artifacts", "."]
        proc = self._runner(art_cmd, cwd=str(local_dir), capture_output=True, text=True, timeout=180)
        if proc.returncode == 255:
            raise NetworkInterruptedError(f"SSH dropped during scp of artifacts/: {proc.stderr.strip()}")
        return "scp"


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", name).strip("_") or "project"


class SSHDetachedExecutor:
    """Runs detached jobs on user-owned SSH servers with full lid-close / resume support."""

    def __init__(
        self,
        *,
        repo: Repository,
        paths: WorkspacePaths,
        config: ExecutionConfig,
        project_name: str,
        transport: SubprocessSSHTransport | None = None,
        auto_approve: bool | None = None,
        confirmer: Callable[[SafetyDecision], bool] | None = None,
    ) -> None:
        self.repo = repo
        self.paths = paths
        self.config = config
        self.project_slug = _slugify(project_name)
        self.transport = transport or SubprocessSSHTransport()
        self.auto_approve = config.auto_approve if auto_approve is None else auto_approve
        self.confirmer = confirmer

    def _expand_remote_base(self, host: str) -> str:
        base = self.config.remote_base_dir
        if base.startswith("~/"):
            proc = self.transport.ssh_exec(host, "printf '%s' \"$HOME\"")
            home = proc.stdout.strip()
            if home:
                return f"{home.rstrip('/')}/{base[2:]}"
        return base.rstrip("/")

    def submit_script(
        self,
        *,
        run_id: str,
        ssh_host: str,
        title: str,
        script_content: str,
        hypothesis: str | None = None,
        remote_python: str = "python3",
        script_args: list[str] | None = None,
        exp_id: str | None = None,
    ) -> dict:
        """Upload script & wrapper, launch detached remote job, and commit `remote_jobs` to SQLite."""
        eid = exp_id or new_id("exp")
        jid = new_id("rjob")
        exp_dir = (self.paths.experiments_dir / eid).resolve()
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "artifacts").mkdir(exist_ok=True)

        script_path = exp_dir / "script.py"
        script_path.write_text(script_content, encoding="utf-8")
        wrapper_path = exp_dir / "_labclaw_run.sh"
        wrapper_path.write_text(WRAPPER_TEMPLATE_PATH.read_text(encoding="utf-8"), encoding="utf-8")

        remote_cmd_parts = [remote_python, "script.py", *(script_args or [])]
        decision = evaluate_command_safety(
            remote_cmd_parts,
            workspace_root=self.paths.root,
            workdir=exp_dir,
            script_content=script_content,
            is_ssh=True,
        )
        enforce_safety(decision, auto_approve=self.auto_approve, confirmer=self.confirmer)

        remote_base = self._expand_remote_base(ssh_host)
        remote_dir = f"{remote_base}/{self.project_slug}/{jid}"

        self.transport.upload_files(
            ssh_host,
            exp_dir,
            remote_dir,
            ["script.py", "_labclaw_run.sh"],
        )

        # Launch completely detached from SSH session (setsid if available, else nohup)
        quoted_dir = shlex.quote(remote_dir)
        quoted_args = " ".join(shlex.quote(a) for a in remote_cmd_parts)
        launch_cmd = (
            f"chmod +x {quoted_dir}/_labclaw_run.sh && "
            f"(if command -v setsid >/dev/null 2>&1; then "
            f"setsid sh {quoted_dir}/_labclaw_run.sh {quoted_dir} {quoted_args} </dev/null >/dev/null 2>&1 & "
            f"else "
            f"nohup sh {quoted_dir}/_labclaw_run.sh {quoted_dir} {quoted_args} </dev/null >/dev/null 2>&1 & "
            f"fi; echo $!)"
        )
        proc = self.transport.ssh_exec(ssh_host, launch_cmd)
        if proc.returncode != 0:
            raise ExecutionError(
                f"Failed to launch detached remote job on '{ssh_host}': {proc.stderr.strip()}",
                exit_code=proc.returncode,
                stderr=proc.stderr,
            )

        pid_str = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
        remote_pid = int(pid_str) if pid_str.isdigit() else None

        rel_workdir = str(exp_dir.relative_to(self.paths.root))
        self.repo.create_experiment(
            exp_id=eid,
            run_id=run_id,
            title=title,
            hypothesis=hypothesis,
            execution_target=f"ssh:{ssh_host}",
            command=" ".join(remote_cmd_parts),
            workdir=rel_workdir,
        )
        return self.repo.create_remote_job(
            job_id=jid,
            exp_id=eid,
            ssh_host=ssh_host,
            remote_dir=remote_dir,
            remote_pid=remote_pid,
        )

    def submit_repo_command(
        self,
        *,
        run_id: str,
        ssh_host: str,
        title: str,
        worktree_dir: Path,
        command_parts: list[str],
        hypothesis: str | None = None,
        exp_id: str | None = None,
    ) -> dict:
        """Upload an isolated repo worktree + wrapper, launch detached remote command, record remote_job."""
        eid = exp_id or new_id("exp")
        jid = new_id("rjob")
        exp_dir = (self.paths.experiments_dir / eid).resolve()
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "artifacts").mkdir(exist_ok=True)

        decision = evaluate_command_safety(
            command_parts,
            workspace_root=self.paths.root,
            workdir=worktree_dir,
            is_ssh=True,
        )
        enforce_safety(decision, auto_approve=self.auto_approve, confirmer=self.confirmer)

        wrapper_path = exp_dir / "_labclaw_run.sh"
        wrapper_path.write_text(WRAPPER_TEMPLATE_PATH.read_text(encoding="utf-8"), encoding="utf-8")

        remote_base = self._expand_remote_base(ssh_host)
        remote_dir = f"{remote_base}/{self.project_slug}/{jid}"

        self.transport.upload_directory(ssh_host, worktree_dir, remote_dir)
        self.transport.upload_files(ssh_host, exp_dir, remote_dir, ["_labclaw_run.sh"])

        quoted_dir = shlex.quote(remote_dir)
        quoted_args = " ".join(shlex.quote(a) for a in command_parts)
        launch_cmd = (
            f"chmod +x {quoted_dir}/_labclaw_run.sh && "
            f"(if command -v setsid >/dev/null 2>&1; then "
            f"setsid sh {quoted_dir}/_labclaw_run.sh {quoted_dir} {quoted_args} </dev/null >/dev/null 2>&1 & "
            f"else "
            f"nohup sh {quoted_dir}/_labclaw_run.sh {quoted_dir} {quoted_args} </dev/null >/dev/null 2>&1 & "
            f"fi; echo $!)"
        )
        proc = self.transport.ssh_exec(ssh_host, launch_cmd)
        if proc.returncode != 0:
            raise ExecutionError(
                f"Failed to launch detached remote repo job on '{ssh_host}': {proc.stderr.strip()}",
                exit_code=proc.returncode,
                stderr=proc.stderr,
            )

        pid_str = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
        remote_pid = int(pid_str) if pid_str.isdigit() else None

        rel_workdir = str(exp_dir.relative_to(self.paths.root))
        self.repo.create_experiment(
            exp_id=eid,
            run_id=run_id,
            title=title,
            hypothesis=hypothesis,
            execution_target=f"ssh:{ssh_host}",
            command=" ".join(command_parts),
            workdir=rel_workdir,
        )
        return self.repo.create_remote_job(
            job_id=jid,
            exp_id=eid,
            ssh_host=ssh_host,
            remote_dir=remote_dir,
            remote_pid=remote_pid,
        )

    def poll_once(self, job: dict) -> RemotePollState:
        """Probe remote job status, exit_code, and PID liveness in a single SSH round-trip."""
        qdir = shlex.quote(str(job["remote_dir"]))
        probe_cmd = (
            f"st=$(cat {qdir}/status 2>/dev/null || echo running); "
            f"rc=$(cat {qdir}/exit_code 2>/dev/null || echo ''); "
            f"pid=$(cat {qdir}/pid 2>/dev/null || echo ''); "
            f"alive=NO; if [ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null; then alive=YES; fi; "
            f"printf 'STATUS=%s\\nEXIT=%s\\nPID=%s\\nALIVE=%s\\n' \"$st\" \"$rc\" \"$pid\" \"$alive\""
        )
        proc = self.transport.ssh_exec(str(job["ssh_host"]), probe_cmd)
        kv: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()

        raw_status = kv.get("STATUS", "running")
        pid = int(kv["PID"]) if kv.get("PID", "").isdigit() else job.get("remote_pid")
        exit_code = int(kv["EXIT"]) if kv.get("EXIT", "").lstrip("-").isdigit() else None
        alive = kv.get("ALIVE") == "YES"

        if raw_status == "completed":
            return RemotePollState(status="completed", pid=pid, exit_code=exit_code or 0, alive=False)
        if raw_status == "failed":
            return RemotePollState(status="failed", pid=pid, exit_code=exit_code if exit_code is not None else 1, alive=False)

        # Process vanished while status remained "running" -> likely OOM / SIGKILL!
        if pid is not None and not alive and exit_code is None:
            return RemotePollState(status="failed", pid=pid, exit_code=137, alive=False, oom_suspected=True)

        return RemotePollState(status="running", pid=pid, exit_code=exit_code, alive=alive)

    def sync_and_finalize(self, job: dict, poll_state: RemotePollState) -> ExecutionResult:
        """Download finished remote logs/metrics/figures and finalize SQLite experiment & failures."""
        exp = self.repo.get_experiment(str(job["exp_id"]))
        assert exp is not None
        exp_dir = (self.paths.root / str(exp["workdir"])).resolve()

        self.transport.download_results(str(job["ssh_host"]), str(job["remote_dir"]), exp_dir)

        stdout = (exp_dir / "stdout.log").read_text(encoding="utf-8", errors="replace") if (exp_dir / "stdout.log").is_file() else ""
        stderr = (exp_dir / "stderr.log").read_text(encoding="utf-8", errors="replace") if (exp_dir / "stderr.log").is_file() else ""
        metrics = load_metrics_json(exp_dir)

        artifact_ids, figure_paths = collect_and_register_artifacts(
            repo=self.repo,
            workspace_root=self.paths.root,
            exp_dir=exp_dir,
            run_id=str(exp["run_id"]),
            exp_id=str(exp["exp_id"]),
            title=str(exp["title"]),
        )

        exit_code = poll_state.exit_code if poll_state.exit_code is not None else (0 if poll_state.status == "completed" else 1)
        diverged = exit_code == 0 and has_nan_or_inf(metrics)
        diag: ErrorDiagnostic | None = None
        if poll_state.status == "completed" and exit_code == 0 and not diverged:
            final_status = "completed"
            failure_id = None
            failure_category = None
        else:
            final_status = "failed"
            diag = extract_error_diagnostic(
                stderr=stderr,
                stdout=stdout,
                script_path=exp_dir / "script.py",
            )
            failure_category, cause = classify_failure(
                exit_code=exit_code,
                stderr=stderr,
                stdout=stdout,
                metrics=metrics,
                diagnostic=diag,
            )
            if poll_state.oom_suspected:
                failure_category = "oom"
                cause = "Remote process disappeared unexpectedly without writing exit_code (likely OOM killer / SIGKILL)."
            raw_tb = diag.traceback_excerpt or (
                stderr.strip()[-6000:] if stderr.strip() else stdout.strip()[-3000:]
            )
            fail_rec = self.repo.add_failure(
                run_id=str(exp["run_id"]),
                exp_id=str(exp["exp_id"]),
                category=failure_category,
                summary=f"Remote SSH experiment '{exp['title']}' on {job['ssh_host']} failed: {cause}",
                raw_traceback=raw_tb,
                root_cause=cause,
            )
            failure_id = fail_rec["failure_id"]

        self.repo.update_remote_job(
            str(job["job_id"]),
            status=final_status,
            remote_pid=poll_state.pid,
            exit_code=exit_code,
            synced=True,
        )
        self.repo.update_experiment(
            str(exp["exp_id"]),
            status=final_status,
            exit_code=exit_code,
            metrics=metrics,
            finished=True,
        )
        return ExecutionResult(
            exp_id=str(exp["exp_id"]),
            status=final_status,
            exit_code=exit_code,
            workdir=str(exp["workdir"]),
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

    def wait_and_sync(
        self,
        job: dict,
        *,
        max_polls: int | None = None,
        poll_interval: float | None = None,
    ) -> ExecutionResult:
        """Poll a detached remote job until completion; on disconnect, raise RemoteJobWaitingError."""
        interval = self.config.ssh_poll_interval_seconds if poll_interval is None else poll_interval
        polls = 0
        while True:
            try:
                state = self.poll_once(job)
            except NetworkInterruptedError as exc:
                self.repo.update_remote_job(str(job["job_id"]), status="unreachable")
                raise RemoteJobWaitingError(
                    str(job["job_id"]),
                    str(job["ssh_host"]),
                    str(job["remote_dir"]),
                    reason=str(exc),
                ) from exc

            self.repo.update_remote_job(
                str(job["job_id"]),
                status=state.status,
                remote_pid=state.pid,
                exit_code=state.exit_code,
            )
            if state.status in {"completed", "failed"}:
                return self.sync_and_finalize(job, state)

            polls += 1
            if max_polls is not None and polls >= max_polls:
                raise RemoteJobWaitingError(
                    str(job["job_id"]),
                    str(job["ssh_host"]),
                    str(job["remote_dir"]),
                    reason="Remote job still running after poll budget; run `labclaw resume` later.",
                )
            if interval > 0:
                time.sleep(interval)

    def reconcile_run_jobs(self, run_id: str, *, wait: bool = True, max_polls: int | None = None) -> list[ExecutionResult]:
        """Reconcile any unsynced detached remote jobs for a run (used automatically by `resume`)."""
        active = self.repo.list_active_remote_jobs(run_id=run_id)
        results: list[ExecutionResult] = []
        for job in active:
            if wait:
                results.append(self.wait_and_sync(job, max_polls=max_polls))
            else:
                state = self.poll_once(job)
                if state.status in {"completed", "failed"}:
                    results.append(self.sync_and_finalize(job, state))
                else:
                    raise RemoteJobWaitingError(
                        str(job["job_id"]),
                        str(job["ssh_host"]),
                        str(job["remote_dir"]),
                        reason="Remote job still running.",
                    )
        return results
