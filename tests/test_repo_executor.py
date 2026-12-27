"""Tests for multi-file Git Worktree RepoWorkspaceExecutor, --repo CLI, SSH dir sync, and agent tools."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from labclaw.cli import app
from labclaw.config import ExecutionConfig, WorkspacePaths, load_config
from labclaw.db import Repository
from labclaw.engine.phases.experiment import build_experiment_phase
from labclaw.errors import SafetyBlockedError
from labclaw.executors import (
    LocalVenvExecutor,
    RepoWorkspaceExecutor,
    SSHDetachedExecutor,
    SubprocessSSHTransport,
)
from labclaw.llm import LLMResponse, TokenUsage, ToolCall

runner = CliRunner()


def _create_multi_file_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "src").mkdir()
    (repo_dir / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "src" / "algo.py").write_text(
        "def compute_recall(retention: float) -> float:\n"
        "    # Intentional baseline value before agent edit\n"
        "    return round(0.70 + 0.20 * retention, 4)\n",
        encoding="utf-8",
    )
    (repo_dir / "train.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "from src.algo import compute_recall\n\n"
        "acc = compute_recall(0.5)\n"
        "metrics_path = Path(os.environ['LABCLAW_METRICS_PATH'])\n"
        "metrics_path.write_text(json.dumps({'recall_acc': acc, 'retention': 0.5}), encoding='utf-8')\n"
        "art = Path(os.environ['LABCLAW_EXP_DIR']) / 'artifacts'\n"
        "art.mkdir(parents=True, exist_ok=True)\n"
        "Image.new('RGB', (480, 320), (27, 54, 93)).save(art / 'repo_curve.png')\n"
        "print(f'Done recall_acc={acc}')\n",
        encoding="utf-8",
    )
    (repo_dir / ".env").write_text("SECRET_TOKEN=super-secret-value\n", encoding="utf-8")

    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Researcher",
        "GIT_AUTHOR_EMAIL": "r@lab.edu",
        "GIT_COMMITTER_NAME": "Researcher",
        "GIT_COMMITTER_EMAIL": "r@lab.edu",
    }
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(repo_dir), "add", "src/__init__.py", "src/algo.py", "train.py"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init baseline"], check=True, env=git_env)


def test_repo_worktree_isolates_edits_archives_patch_and_blocks_secrets(
    repo: Repository, workspace: WorkspacePaths, tmp_path: Path
) -> None:
    user_repo = tmp_path / "user_ml_repo"
    _create_multi_file_git_repo(user_repo)
    original_algo = (user_repo / "src" / "algo.py").read_text(encoding="utf-8")

    local_exec = LocalVenvExecutor(repo=repo, paths=workspace, config=ExecutionConfig())
    repo_exec = RepoWorkspaceExecutor(
        repo=repo, paths=workspace, config=ExecutionConfig(), local_executor=local_exec
    )
    run = repo.create_run(goal="Improve recall in multi-file repo", target_phases=["experiment"])

    wt = repo_exec.prepare_worktree(run["run_id"], user_repo)
    assert wt.mode == "git_worktree"
    assert wt.base_commit

    # Secret files (.env) and path traversal are strictly BLOCKED
    files = repo_exec.list_files(wt.worktree_dir)
    assert ".env" not in files
    assert "src/algo.py" in files
    with pytest.raises(SafetyBlockedError) as exc1:
        repo_exec.read_file(wt.worktree_dir, ".env")
    assert exc1.value.level == "BLOCKED"
    with pytest.raises(SafetyBlockedError) as exc2:
        repo_exec.read_file(wt.worktree_dir, "../outside.txt")
    assert exc2.value.level == "BLOCKED"
    with pytest.raises(SafetyBlockedError) as exc3:
        repo_exec.apply_patch(wt.worktree_dir, ".env.local", old_text="", new_text="X=1")
    assert exc3.value.level == "BLOCKED"

    # Search, read, patch src/algo.py inside worktree
    hits = repo_exec.search_files(wt.worktree_dir, "compute_recall")
    assert any(h["file"] == "src/algo.py" for h in hits)
    patch_res = repo_exec.apply_patch(
        wt.worktree_dir,
        "src/algo.py",
        old_text="return round(0.70 + 0.20 * retention, 4)",
        new_text="return round(0.85 + 0.14 * retention, 4)",
    )
    assert patch_res["ok"] is True

    # Run experiment in isolated worktree -> captures metrics, PNG figure, AND changes.patch!
    res, patch_rel, diff_stat = repo_exec.run_repo_command(
        run_id=run["run_id"],
        wt_dir=wt.worktree_dir,
        title="Improved Recall Patch",
        command="python train.py",
    )
    assert res.status == "completed"
    assert res.metrics["recall_acc"] == 0.92
    assert len(res.figure_paths) == 1
    assert patch_rel is not None and patch_rel.endswith("changes.patch")
    patch_file = workspace.root / patch_rel
    assert patch_file.is_file()
    assert "+    return round(0.85 + 0.14 * retention, 4)" in patch_file.read_text(encoding="utf-8")
    assert "src/algo.py" in diff_stat

    # CRITICAL: User's original Git repo MUST remain 100% untouched!
    assert (user_repo / "src" / "algo.py").read_text(encoding="utf-8") == original_algo
    st = subprocess.run(["git", "-C", str(user_repo), "status", "--porcelain"], capture_output=True, text=True)
    assert "src/algo.py" not in st.stdout

    repo_exec.cleanup_worktree(wt)
    assert not wt.worktree_dir.exists()


def test_repo_executor_falls_back_to_isolated_copy_for_non_git_directory(
    repo: Repository, workspace: WorkspacePaths, tmp_path: Path
) -> None:
    plain_dir = tmp_path / "plain_project"
    plain_dir.mkdir()
    (plain_dir / "eval.py").write_text(
        "import json, os\nfrom pathlib import Path\n"
        "Path(os.environ['LABCLAW_METRICS_PATH']).write_text(json.dumps({'score': 0.88}))\n",
        encoding="utf-8",
    )
    (plain_dir / ".env").write_text("SECRET=nope\n", encoding="utf-8")

    local_exec = LocalVenvExecutor(repo=repo, paths=workspace, config=ExecutionConfig())
    repo_exec = RepoWorkspaceExecutor(
        repo=repo, paths=workspace, config=ExecutionConfig(), local_executor=local_exec
    )
    run = repo.create_run(goal="Plain non-git repo", target_phases=["experiment"])
    wt = repo_exec.prepare_worktree(run["run_id"], plain_dir)
    assert wt.mode == "isolated_copy"
    assert not (wt.worktree_dir / ".env").exists()

    res, _, _ = repo_exec.run_repo_command(
        run_id=run["run_id"],
        wt_dir=wt.worktree_dir,
        title="Plain Eval",
        command="python eval.py",
    )
    assert res.status == "completed"
    assert res.metrics["score"] == 0.88


def test_ssh_transport_upload_directory_supports_rsync_and_tar_scp_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "train.py").write_text("print('hi')\n", encoding="utf-8")
    (wt / ".env").write_text("SECRET=1\n", encoding="utf-8")

    # 1) Both sides have rsync -> uses rsync with excludes
    seen_rsync: list[list[str]] = []

    def _runner_rsync(cmd, **kwargs):
        seen_rsync.append(list(cmd))
        if "command -v rsync" in " ".join(cmd):
            return subprocess.CompletedProcess(cmd, 0, stdout="YES\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("labclaw.executors.ssh.shutil.which", lambda name: f"/usr/bin/{name}")
    tr_rsync = SubprocessSSHTransport(runner=_runner_rsync)
    mode = tr_rsync.upload_directory("lab-gpu", wt, "/home/u/job1")
    assert mode == "rsync"
    rsync_cmd = [c for c in seen_rsync if c[0].endswith("rsync")][0]
    assert "--exclude" in rsync_cmd and ".env" in rsync_cmd and ".git" in rsync_cmd

    # 2) No rsync -> packs stdlib tar.gz + single scp + remote tar -xzf
    seen_scp: list[list[str]] = []

    def _runner_scp(cmd, **kwargs):
        seen_scp.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("labclaw.executors.ssh.shutil.which", lambda name: None if name == "rsync" else f"/usr/bin/{name}")
    tr_scp = SubprocessSSHTransport(runner=_runner_scp)
    mode2 = tr_scp.upload_directory("lab-gpu", wt, "/home/u/job2")
    assert mode2 == "scp"
    assert any(c[0].endswith("scp") and "_labclaw_repo.tar.gz" in " ".join(c) for c in seen_scp)
    assert any("tar -xzf _labclaw_repo.tar.gz" in " ".join(c) for c in seen_scp)


def test_experiment_phase_repo_mode_and_cli_direct_repo_cmd(
    repo: Repository, workspace: WorkspacePaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_repo = tmp_path / "agent_repo"
    _create_multi_file_git_repo(user_repo)
    cfg = load_config(workspace.root)
    local_exec = LocalVenvExecutor(repo=repo, paths=workspace, config=cfg.execution, auto_approve=True)
    ssh_exec = SSHDetachedExecutor(
        repo=repo, paths=workspace, config=cfg.execution, project_name=cfg.project_name
    )

    seen_tool_names: list[str] = []
    run_outputs: list[dict[str, Any]] = []

    class _RepoAgentLLM:
        provider = "openai_compat"
        model = "gpt-4o-mini"

        def __init__(self) -> None:
            self.step = 0

        def complete(self, messages, *, tools=None, json_mode=False) -> LLMResponse:
            self.step += 1
            if self.step == 1:
                seen_tool_names.extend(t.name for t in (tools or []))
                return LLMResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="r1",
                            name="repo_apply_patch",
                            arguments={
                                "path": "src/algo.py",
                                "old_text": "return round(0.70 + 0.20 * retention, 4)",
                                "new_text": "return round(0.88 + 0.10 * retention, 4)",
                            },
                        ),
                        ToolCall(
                            id="r2",
                            name="repo_run_command",
                            arguments={"title": "Patched Repo Run", "command": "python train.py"},
                        ),
                    ],
                    usage=TokenUsage(prompt_tokens=60, completion_tokens=30),
                    model="gpt-4o-mini",
                    provider="openai_compat",
                )
            run_outputs.append(json.loads(messages[-1].content))
            return LLMResponse(
                content="Patched src/algo.py in isolated worktree; recall_acc improved to 0.93.",
                usage=TokenUsage(prompt_tokens=70, completion_tokens=20),
                model="gpt-4o-mini",
                provider="openai_compat",
            )

    run = repo.create_run(
        goal="Boost recall_acc in multi-file repo",
        target_phases=["experiment"],
        config_snapshot={**cfg.model_dump(mode="json"), "repo_path": str(user_repo)},
    )
    phase = build_experiment_phase(
        repo=repo,
        config=cfg,
        llm=_RepoAgentLLM(),
        local_executor=local_exec,
        ssh_executor=ssh_exec,
    )
    out = phase(run["run_id"], run)
    assert out["experiment_count"] == 1
    assert {"repo_list_files", "repo_search", "repo_read_file", "repo_apply_patch", "repo_run_command", "repo_diff_summary"}.issubset(
        set(seen_tool_names)
    )
    assert run_outputs[0]["status"] == "completed"
    assert run_outputs[0]["metrics"]["recall_acc"] == 0.93
    assert run_outputs[0]["patch_path"].endswith("changes.patch")

    # Direct CLI `labclaw exp --repo ... --cmd "python train.py"` zero-LLM path
    monkeypatch.chdir(workspace.root)
    cli_res = runner.invoke(
        app, ["exp", "Direct Repo Smoke", "--repo", str(user_repo), "--cmd", "python train.py"]
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert "0.8" in cli_res.output
