"""Phase 3 tests: local venv executor, artifact/metric capture, failure classification, and safety policy."""

from __future__ import annotations

from pathlib import Path

import pytest

from labclaw.config import ExecutionConfig, WorkspacePaths
from labclaw.db import Repository
from labclaw.errors import SafetyBlockedError
from labclaw.executors import LocalVenvExecutor, enforce_safety, evaluate_command_safety

SAMPLE_EXP_PATH = Path(__file__).resolve().parents[1] / "examples" / "sample_experiment.py"


def test_local_executor_runs_sample_experiment_and_captures_figures(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    run = repo.create_run(goal="Ablation study", target_phases=["experiment"])
    executor = LocalVenvExecutor(repo=repo, paths=workspace, config=ExecutionConfig())
    script = SAMPLE_EXP_PATH.read_text(encoding="utf-8")

    res = executor.run_script(
        run_id=run["run_id"],
        title="Synthetic Sparsity Ablation",
        hypothesis="0.5 retention keeps >85% accuracy",
        script_content=script,
    )
    assert res.status == "completed"
    assert res.exit_code == 0
    assert res.metrics["best_accuracy"] > 0.85
    assert len(res.figure_paths) == 1
    assert res.figure_paths[0].endswith("ablation_curve.png")
    assert (workspace.root / res.figure_paths[0]).is_file()

    arts = repo.list_artifacts(kind="figure", exp_id=res.exp_id)
    assert len(arts) == 1
    assert arts[0]["sha256"]


def test_local_executor_records_oom_timeout_and_nan_divergence_failures(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    run = repo.create_run(goal="Failure capture tests", target_phases=["experiment"])
    executor = LocalVenvExecutor(repo=repo, paths=workspace, config=ExecutionConfig())

    # 1) OOM failure
    res_oom = executor.run_script(
        run_id=run["run_id"],
        title="OOM Test",
        script_content='import sys\nsys.stderr.write("RuntimeError: CUDA out of memory\\n")\nsys.exit(1)\n',
    )
    assert res_oom.status == "failed"
    assert res_oom.failure_category == "oom"
    assert res_oom.failure_id is not None

    # 2) Divergence (NaN metric)
    res_nan = executor.run_script(
        run_id=run["run_id"],
        title="Divergence Test",
        script_content='import json, os\nopen(os.environ["LABCLAW_METRICS_PATH"], "w").write(json.dumps({"loss": "NaN"}))\n',
    )
    assert res_nan.status == "failed"
    assert res_nan.failure_category == "diverged"

    # 3) Timeout
    res_to = executor.run_script(
        run_id=run["run_id"],
        title="Timeout Test",
        script_content="import time\ntime.sleep(5)\n",
        timeout_seconds=1,
    )
    assert res_to.status == "timeout"
    assert res_to.failure_category == "timeout"

    fails = repo.list_failures(run_id=run["run_id"])
    categories = {f["category"] for f in fails}
    assert {"oom", "diverged", "timeout"} == categories


def test_safety_policy_blocks_dangerous_commands_even_with_auto_approve(
    workspace: WorkspacePaths,
) -> None:
    exp_dir = workspace.experiments_dir / "exp_1"
    exp_dir.mkdir(parents=True)

    # Routine python script inside workspace -> SAFE
    d_safe = evaluate_command_safety(
        ["python3", "script.py"], workspace_root=workspace.root, workdir=exp_dir
    )
    assert d_safe.level == "SAFE"
    enforce_safety(d_safe, auto_approve=False)

    # Package installation -> CONFIRM
    d_pip = evaluate_command_safety(
        "uv pip install torch", workspace_root=workspace.root, workdir=exp_dir
    )
    assert d_pip.level == "CONFIRM"
    with pytest.raises(SafetyBlockedError):
        enforce_safety(d_pip, auto_approve=False)
    enforce_safety(d_pip, auto_approve=True)

    # Destructive rm -rf -> BLOCKED even with auto_approve=True
    d_rm = evaluate_command_safety(
        "rm -rf /tmp/important", workspace_root=workspace.root, workdir=exp_dir
    )
    assert d_rm.level == "BLOCKED"
    with pytest.raises(SafetyBlockedError):
        enforce_safety(d_rm, auto_approve=True)

    # Path traversal outside workspace -> BLOCKED
    d_trav = evaluate_command_safety(
        ["python3", "../../../etc/passwd"], workspace_root=workspace.root, workdir=exp_dir
    )
    assert d_trav.level == "BLOCKED"

    # Inline script reading ~/.ssh -> BLOCKED
    d_ssh = evaluate_command_safety(
        ["python3", "script.py"],
        workspace_root=workspace.root,
        workdir=exp_dir,
        script_content='open("~/.ssh/id_rsa").read()',
    )
    assert d_ssh.level == "BLOCKED"
