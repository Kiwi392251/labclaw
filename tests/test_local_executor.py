"""Phase 3 tests: local venv executor, artifact/metric capture, failure classification, and safety policy."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from labclaw.config import ExecutionConfig, WorkspacePaths, load_config
from labclaw.db import Repository
from labclaw.engine.phases.experiment import build_experiment_phase
from labclaw.errors import SafetyBlockedError
from labclaw.executors import (
    LocalVenvExecutor,
    SSHDetachedExecutor,
    enforce_safety,
    evaluate_command_safety,
    validate_package_specs,
)
from labclaw.llm import LLMResponse, TokenUsage, ToolCall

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


def test_probe_available_packages_detects_installed_and_missing(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    executor = LocalVenvExecutor(repo=repo, paths=workspace, config=ExecutionConfig())
    probed = executor.probe_available_packages(("PIL", "json", "nonexistent_labclaw_pkg_xyz"))
    assert probed["PIL"] is True
    assert probed["json"] is True
    assert probed["nonexistent_labclaw_pkg_xyz"] is False


def test_install_packages_blocks_unsafe_specs_even_with_auto_approve(
    repo: Repository, workspace: WorkspacePaths
) -> None:
    executor = LocalVenvExecutor(
        repo=repo, paths=workspace, config=ExecutionConfig(), auto_approve=True
    )
    bad_specs = [
        ["numpy; rm -rf /"],
        ["https://evil.example/pkg.whl"],
        ["git+https://github.com/org/repo.git"],
        ["--index-url=http://evil.example/simple"],
        ["-r requirements.txt"],
        ["../localpkg"],
        ["/tmp/localpkg"],
        ["pkg @ https://evil.example/a.whl"],
        [""],
        [f"pkg{i}" for i in range(11)],
    ]
    for specs in bad_specs:
        with pytest.raises(SafetyBlockedError) as exc_info:
            executor.install_packages(specs)
        assert exc_info.value.level == "BLOCKED", f"Expected BLOCKED for {specs!r}"
    assert not workspace.venv_dir.exists()

    # Valid specs including extras & PEP-440 version bounds pass cleanly and deduplicate
    assert validate_package_specs(["numpy>=1.26,<2.2", "matplotlib", "NUMPY>=1.26,<2.2", "torch[cpu]"]) == [
        "numpy>=1.26,<2.2",
        "matplotlib",
        "torch[cpu]",
    ]


def test_install_packages_requires_confirm_and_targets_isolated_project_venv(
    repo: Repository, workspace: WorkspacePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Without auto_approve / confirmer -> CONFIRM error with ZERO venv mutation on disk
    unapproved = LocalVenvExecutor(
        repo=repo, paths=workspace, config=ExecutionConfig(), auto_approve=False
    )
    with pytest.raises(SafetyBlockedError) as exc_info:
        unapproved.install_packages(["numpy", "matplotlib"])
    assert exc_info.value.level == "CONFIRM"
    assert not workspace.venv_dir.exists()

    # 2) With auto_approve=True -> installs cleanly into isolated `.labclaw/venv` without shell=True
    approved = LocalVenvExecutor(
        repo=repo, paths=workspace, config=ExecutionConfig(), auto_approve=True
    )
    fake_venv_py = workspace.venv_dir / "bin" / "python"
    recorded: dict[str, Any] = {}

    def _fake_resolve(*, create_venv: bool = False) -> str:
        if create_venv:
            fake_venv_py.parent.mkdir(parents=True, exist_ok=True)
            fake_venv_py.write_text("", encoding="utf-8")
            return str(fake_venv_py)
        return str(fake_venv_py) if fake_venv_py.is_file() else "/usr/bin/python3"

    def _fake_run(cmd, **kwargs):
        recorded["cmd"] = cmd
        recorded["shell"] = kwargs.get("shell", False)
        return subprocess.CompletedProcess(cmd, 0, stdout="Installed numpy matplotlib\n", stderr="")

    monkeypatch.setattr(approved, "resolve_python", _fake_resolve)
    monkeypatch.setattr(approved, "probe_available_packages", lambda: {"numpy": True, "matplotlib": True})
    monkeypatch.setattr("labclaw.executors.local.subprocess.run", _fake_run)

    res = approved.install_packages(["numpy>=1.26", "matplotlib"])
    assert res["ok"] is True
    assert res["installed"] == ["numpy>=1.26", "matplotlib"]
    assert res["python"] == str(fake_venv_py)
    assert res["available_packages"] == {"numpy": True, "matplotlib": True}
    assert recorded["shell"] is False
    assert isinstance(recorded["cmd"], list)
    assert str(fake_venv_py) in recorded["cmd"]
    assert "numpy>=1.26" in recorded["cmd"]
    assert "matplotlib" in recorded["cmd"]

    # 3) Failed first-time install rolls back freshly created `.labclaw/venv`
    import shutil

    shutil.rmtree(workspace.venv_dir, ignore_errors=True)
    assert not workspace.venv_dir.exists()

    def _fake_fail_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="No matching distribution found")

    monkeypatch.setattr("labclaw.executors.local.subprocess.run", _fake_fail_run)
    fail_res = approved.install_packages(["definitely-not-a-real-package-xyz"])
    assert fail_res["ok"] is False
    assert fail_res["installed"] == []
    assert not workspace.venv_dir.exists()


def test_experiment_phase_injects_preflight_packages_and_wires_install_tool(
    repo: Repository, workspace: WorkspacePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(workspace.root)
    local_exec = LocalVenvExecutor(
        repo=repo, paths=workspace, config=cfg.execution, auto_approve=True
    )
    ssh_exec = SSHDetachedExecutor(
        repo=repo, paths=workspace, config=cfg.execution, project_name=cfg.project_name
    )

    installed_calls: list[list[str]] = []
    monkeypatch.setattr(
        local_exec,
        "probe_available_packages",
        lambda: {"numpy": False, "matplotlib": False, "PIL": True},
    )

    def _fake_install(pkgs: list[str], *, timeout_seconds: int = 180) -> dict[str, Any]:
        installed_calls.append(pkgs)
        return {
            "ok": True,
            "exit_code": 0,
            "python": str(workspace.venv_dir / "bin" / "python"),
            "installed": pkgs,
            "stdout_tail": "Installed",
            "stderr_tail": "",
            "available_packages": {"numpy": True, "matplotlib": True, "PIL": True},
        }

    monkeypatch.setattr(local_exec, "install_packages", _fake_install)

    seen_prompts: list[str] = []
    seen_tool_names: list[list[str]] = []

    class _StubLLM:
        provider = "openai_compat"
        model = "gpt-4o-mini"

        def __init__(self, responses: list[LLMResponse]) -> None:
            self._responses = list(responses)

        def complete(self, messages, *, tools=None, json_mode=False) -> LLMResponse:
            seen_prompts.append(messages[1].content)
            seen_tool_names.append([t.name for t in (tools or [])])
            return self._responses.pop(0)

    # Local run: exposes `install_packages` and injects pre-flight package status
    llm_local = _StubLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="inst_1",
                        name="install_packages",
                        arguments={"packages": ["numpy", "matplotlib"]},
                    )
                ],
                usage=TokenUsage(prompt_tokens=50, completion_tokens=20),
                model="gpt-4o-mini",
                provider="openai_compat",
            ),
            LLMResponse(
                content="Installed packages and finished check.",
                usage=TokenUsage(prompt_tokens=60, completion_tokens=20),
                model="gpt-4o-mini",
                provider="openai_compat",
            ),
        ]
    )
    run_local = repo.create_run(
        goal="Test local install tool", target_phases=["experiment"], execution_target="local"
    )
    phase_local = build_experiment_phase(
        repo=repo,
        config=cfg,
        llm=llm_local,
        local_executor=local_exec,
        ssh_executor=ssh_exec,
    )
    phase_local(run_local["run_id"], run_local)

    assert "Local Python pre-flight packages:" in seen_prompts[0]
    assert "installed=['PIL']" in seen_prompts[0]
    assert "missing=['numpy', 'matplotlib']" in seen_prompts[0]
    assert "install_packages" in seen_tool_names[0]
    assert installed_calls == [["numpy", "matplotlib"]]

    # SSH run: does NOT expose local `install_packages` or inject local probe
    seen_prompts.clear()
    seen_tool_names.clear()
    llm_ssh = _StubLLM(
        [
            LLMResponse(
                content="Checked SSH experiment target.",
                usage=TokenUsage(prompt_tokens=40, completion_tokens=15),
                model="gpt-4o-mini",
                provider="openai_compat",
            )
        ]
    )
    run_ssh = repo.create_run(
        goal="Test SSH target", target_phases=["experiment"], execution_target="ssh:gpu-box"
    )
    phase_ssh = build_experiment_phase(
        repo=repo,
        config=cfg,
        llm=llm_ssh,
        local_executor=local_exec,
        ssh_executor=ssh_exec,
    )
    phase_ssh(run_ssh["run_id"], run_ssh)

    assert "Local Python pre-flight packages:" not in seen_prompts[0]
    assert "install_packages" not in seen_tool_names[0]
