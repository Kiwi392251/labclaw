"""Phase 3 tests: POSIX remote wrapper, bidirectional rsync/scp fallback, lid-close resume, and OOM detection."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from labclaw.config import ExecutionConfig, WorkspacePaths
from labclaw.db import Repository
from labclaw.errors import RemoteJobWaitingError
from labclaw.executors.ssh import (
    WRAPPER_TEMPLATE_PATH,
    SSHDetachedExecutor,
    SubprocessSSHTransport,
)


def test_remote_wrapper_posix_execution(tmp_path: Path) -> None:
    """Execute the real remote_wrapper.sh via /bin/sh to validate POSIX compliance & status files."""
    job_dir = tmp_path / "remote_job_001"
    job_dir.mkdir()
    wrapper = job_dir / "_labclaw_run.sh"
    wrapper.write_text(WRAPPER_TEMPLATE_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    script = job_dir / "script.py"
    script.write_text(
        'import json, os\n'
        'print("hello from remote")\n'
        'with open(os.environ["LABCLAW_METRICS_PATH"], "w") as f:\n'
        '    json.dump({"acc": 0.91}, f)\n',
        encoding="utf-8",
    )

    proc = subprocess.run(
        ["/bin/sh", str(wrapper), str(job_dir), sys.executable, "script.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (job_dir / "status").read_text().strip() == "completed"
    assert (job_dir / "exit_code").read_text().strip() == "0"
    assert (job_dir / "pid").read_text().strip().isdigit()
    assert "hello from remote" in (job_dir / "stdout.log").read_text()
    assert json.loads((job_dir / "metrics.json").read_text()) == {"acc": 0.91}


def test_bidirectional_rsync_to_scp_fallback_uses_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded_cmds: list[tuple[list[str], str | None]] = []

    def fake_runner(cmd, *, cwd=None, **kwargs):
        recorded_cmds.append((list(cmd), cwd))
        cmd_str = " ".join(cmd)
        if "for f in stdout.log" in cmd_str:
            return subprocess.CompletedProcess(cmd, 0, stdout="stdout.log\nmetrics.json\n", stderr="")
        if "command -v rsync" in cmd_str:
            return subprocess.CompletedProcess(cmd, 0, stdout="NO\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    local_dir = tmp_path / "exp_local"
    local_dir.mkdir()
    (local_dir / "script.py").write_text("print(1)\n", encoding="utf-8")
    (local_dir / "_labclaw_run.sh").write_text("#!/bin/sh\n", encoding="utf-8")

    # Case 1: Local machine lacks rsync (e.g. native Windows OpenSSH)
    monkeypatch.setattr("shutil.which", lambda name: None if name == "rsync" else f"/usr/bin/{name}")
    t_win = SubprocessSSHTransport(runner=fake_runner)
    mode_up = t_win.upload_files("lab-gpu", local_dir, "/home/u/jobs/j1", ["script.py", "_labclaw_run.sh"])
    assert mode_up == "scp"
    mode_dn = t_win.download_results("lab-gpu", "/home/u/jobs/j1", local_dir)
    assert mode_dn == "scp"

    scp_cmds = [(c, cwd) for c, cwd in recorded_cmds if c[0].endswith("scp")]
    assert len(scp_cmds) >= 3
    for cmd, cwd in scp_cmds:
        assert cwd == str(local_dir)
        # Ensure local path arguments are relative (no Windows C:\ or /abs/path colons)
        local_args = [a for a in cmd[1:] if not a.startswith("-") and ":" not in a]
        assert all(not Path(a).is_absolute() for a in local_args)

    # Case 2: Local has rsync, remote does NOT -> still falls back to scp
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    t_remote_missing = SubprocessSSHTransport(runner=fake_runner)
    assert t_remote_missing.choose_sync_mode("minimal-linux") == "scp"

    # Case 3: Both local and remote have rsync -> uses rsync
    def rsync_both_runner(cmd, **kwargs):
        if "command -v rsync" in " ".join(cmd):
            return subprocess.CompletedProcess(cmd, 0, stdout="YES\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    t_both = SubprocessSSHTransport(runner=rsync_both_runner)
    assert t_both.choose_sync_mode("full-linux") == "rsync"


def test_ssh_lid_close_disconnect_and_resume_reconcile(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    """Simulate: submit detached SSH job -> network drops (rc=255) -> resume reconnects & pulls figure."""
    run = repo.create_run(
        goal="GPU training", target_phases=["experiment"], execution_target="ssh:lab-gpu"
    )
    poll_phase = {"step": 0}

    def fake_runner(cmd, *, cwd=None, **kwargs):
        cmd_str = " ".join(cmd)
        if 'printf \'%s\' "$HOME"' in cmd_str:
            return subprocess.CompletedProcess(cmd, 0, stdout="/home/researcher", stderr="")
        if "command -v rsync" in cmd_str:
            return subprocess.CompletedProcess(cmd, 0, stdout="YES\n", stderr="")
        if "mkdir -p" in cmd_str:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "chmod +x" in cmd_str:
            return subprocess.CompletedProcess(cmd, 0, stdout="42424\n", stderr="")
        if "STATUS=%s" in cmd_str:
            poll_phase["step"] += 1
            if poll_phase["step"] == 1:
                # Laptop lid closed / Wi-Fi lost! OpenSSH returns 255
                return subprocess.CompletedProcess(
                    cmd, 255, stdout="", stderr="ssh: Could not resolve hostname lab-gpu"
                )
            # Next morning on `labclaw resume`: remote finished cleanly!
            return subprocess.CompletedProcess(
                cmd, 0, stdout="STATUS=completed\nEXIT=0\nPID=42424\nALIVE=NO\n", stderr=""
            )
        if cmd[0].endswith("rsync") and cwd and "stdout.log" in cmd_str:
            # Simulate pulling remote outputs into local exp dir
            local_dir = Path(cwd)
            (local_dir / "stdout.log").write_text("epoch 10 done\n", encoding="utf-8")
            (local_dir / "stderr.log").write_text("", encoding="utf-8")
            (local_dir / "metrics.json").write_text(json.dumps({"val_acc": 0.932}), encoding="utf-8")
            art_dir = local_dir / "artifacts"
            art_dir.mkdir(exist_ok=True)
            Image.new("RGB", (320, 200), (30, 80, 140)).save(art_dir / "loss_curve.png")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    transport = SubprocessSSHTransport(runner=fake_runner)
    executor = SSHDetachedExecutor(
        repo=repo,
        paths=workspace,
        config=ExecutionConfig(auto_approve=True, ssh_poll_interval_seconds=1),
        project_name="Demo Study",
        transport=transport,
    )

    job = executor.submit_script(
        run_id=run["run_id"],
        ssh_host="lab-gpu",
        title="GPU Fine-Tune",
        script_content="print('training')\n",
    )
    assert job["remote_pid"] == 42424
    assert len(repo.list_active_remote_jobs(run_id=run["run_id"])) == 1

    # Poll #1 simulates laptop sleep / disconnect -> cleanly raises RemoteJobWaitingError
    with pytest.raises(RemoteJobWaitingError):
        executor.wait_and_sync(job, poll_interval=0)
    assert repo.get_remote_job(job["job_id"])["status"] == "unreachable"

    # Next morning: `reconcile_run_jobs` reconnects, pulls metrics & PNG figure, marks synced!
    reconciled = executor.reconcile_run_jobs(run["run_id"], wait=True)
    assert len(reconciled) == 1
    assert reconciled[0].status == "completed"
    assert reconciled[0].metrics["val_acc"] == 0.932
    assert any(p.endswith("loss_curve.png") for p in reconciled[0].figure_paths)
    assert repo.list_active_remote_jobs(run_id=run["run_id"]) == []


def test_ssh_detects_silent_oom_killed_remote_process(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    run = repo.create_run(goal="OOM check", target_phases=["experiment"], execution_target="ssh:lab-gpu")

    def fake_runner(cmd, *, cwd=None, **kwargs):
        cmd_str = " ".join(cmd)
        if 'printf \'%s\' "$HOME"' in cmd_str:
            return subprocess.CompletedProcess(cmd, 0, stdout="/home/u", stderr="")
        if "command -v rsync" in cmd_str:
            return subprocess.CompletedProcess(cmd, 0, stdout="YES\n", stderr="")
        if "chmod +x" in cmd_str:
            return subprocess.CompletedProcess(cmd, 0, stdout="9001\n", stderr="")
        if "STATUS=%s" in cmd_str:
            # status still "running", exit_code empty, but PID is DEAD -> OOM killer!
            return subprocess.CompletedProcess(
                cmd, 0, stdout="STATUS=running\nEXIT=\nPID=9001\nALIVE=NO\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    executor = SSHDetachedExecutor(
        repo=repo,
        paths=workspace,
        config=ExecutionConfig(auto_approve=True),
        project_name="OOM Demo",
        transport=SubprocessSSHTransport(runner=fake_runner),
    )
    job = executor.submit_script(
        run_id=run["run_id"], ssh_host="lab-gpu", title="Huge Batch", script_content="pass\n"
    )
    res = executor.wait_and_sync(job, poll_interval=0)
    assert res.status == "failed"
    assert res.exit_code == 137
    assert res.failure_category == "oom"
    assert any(f["category"] == "oom" for f in repo.list_failures(run_id=run["run_id"]))
