"""Tiered safety policy and confirmation gateway for Docker-free local and SSH execution."""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from labclaw.errors import SafetyBlockedError

SafetyLevel = Literal["SAFE", "CONFIRM", "BLOCKED"]

_BLOCKED_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r"), "Destructive recursive force-delete (`rm -rf`) is blocked."),
    (re.compile(r"\brm\s+.*\s+(/|~|\$HOME)\b"), "Deleting root or home directory paths is blocked."),
    (re.compile(r"\b(mkfs|fdisk|diskutil\s+erase|dd\s+if=|shutdown|reboot|halt)\b"), "System-destructive command is blocked."),
    (re.compile(r"(curl|wget)\b[^|]*\|\s*(sh|bash|zsh)\b"), "Piping remote downloads directly into a shell is blocked."),
    (re.compile(r"(~|/Users/[^/]+|/home/[^/]+)/\.ssh\b|\.ssh/id_(rsa|ed25519)|/\.aws/|\b/etc/shadow\b"), "Accessing sensitive SSH/cloud/system credentials is blocked."),
    (re.compile(r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;\s*:"), "Fork-bomb pattern is blocked."),
]

_CONFIRM_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b(pip|pip3|uv['\"]?\s+pip|uv['\"]?\s+add|conda|mamba|brew|apt-get|yum)\s+install\b"),
        "Installing packages modifies the environment and requires confirmation.",
    ),
    (re.compile(r"\b(curl|wget|git\s+push|git\s+reset\s+--hard)\b"), "Network transfer or repository mutation requires confirmation."),
]

_SENSITIVE_SCRIPT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"""['"](?:~|/root|/home/[^'"]+|/Users/[^'"]+)/\.ssh(?:/|['"])"""), "Script attempts to access ~/.ssh credentials."),
    (re.compile(r"""['"](?:~|/root|/home/[^'"]+|/Users/[^'"]+)/\.aws(?:/|['"])"""), "Script attempts to access ~/.aws credentials."),
    (re.compile(r"""shutil\.rmtree\s*\(\s*['"](/|~)"""), "Script attempts recursive deletion outside workspace."),
]


@dataclass
class SafetyDecision:
    level: SafetyLevel
    reason: str
    command: str


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def evaluate_command_safety(
    command: str | list[str],
    *,
    workspace_root: Path,
    workdir: Path | None = None,
    script_content: str | None = None,
    is_ssh: bool = False,
) -> SafetyDecision:
    """Classify a command & optional script into SAFE, CONFIRM, or BLOCKED."""
    cmd_str = command if isinstance(command, str) else shlex.join(command)
    tokens = shlex.split(cmd_str) if isinstance(command, str) else list(command)

    # 1) Confine working directory strictly inside workspace_root
    if workdir is not None and not _is_within(workdir, workspace_root):
        return SafetyDecision(
            level="BLOCKED",
            reason=f"Working directory '{workdir}' escapes project workspace '{workspace_root}'.",
            command=cmd_str,
        )

    # 2) Check blocked shell patterns
    for pattern, reason in _BLOCKED_PATTERNS:
        if pattern.search(cmd_str):
            return SafetyDecision(level="BLOCKED", reason=reason, command=cmd_str)

    # 3) Check path traversal tokens escaping workspace_root
    base = (workdir or workspace_root).resolve()
    for tok in tokens[1:]:
        if tok.startswith("-"):
            continue
        if ".." in Path(tok).parts:
            candidate = (base / tok).resolve()
            if not _is_within(candidate, workspace_root):
                return SafetyDecision(
                    level="BLOCKED",
                    reason=f"Path argument '{tok}' traverses outside workspace '{workspace_root}'.",
                    command=cmd_str,
                )
        if tok.startswith(("/", "~")) and any(
            seg in tok for seg in ("/.ssh", "/.aws", "/etc/passwd", "/etc/shadow")
        ):
            return SafetyDecision(
                level="BLOCKED",
                reason=f"Sensitive system/credential path '{tok}' is blocked.",
                command=cmd_str,
            )
        tok_name = Path(tok).name.lower()
        if tok_name == ".env" or tok_name.startswith(".env.") or tok_name.endswith((".pem", ".key")):
            return SafetyDecision(
                level="BLOCKED",
                reason=f"Accessing credential or secret file '{tok}' is blocked.",
                command=cmd_str,
            )

    # 4) Inspect inline script content for high-risk patterns
    if script_content:
        for pattern, reason in _SENSITIVE_SCRIPT_PATTERNS:
            if pattern.search(script_content):
                return SafetyDecision(level="BLOCKED", reason=reason, command=cmd_str)

    # 5) Check CONFIRM patterns
    if is_ssh:
        return SafetyDecision(
            level="CONFIRM",
            reason="Submitting a detached job to remote SSH host requires confirmation.",
            command=cmd_str,
        )

    for pattern, reason in _CONFIRM_PATTERNS:
        if pattern.search(cmd_str):
            return SafetyDecision(level="CONFIRM", reason=reason, command=cmd_str)

    # Routine Python / pytest execution inside isolated workspace or worktree is SAFE
    exe_name = Path(tokens[0]).name.lower() if tokens else ""
    if exe_name.startswith("python") or exe_name in {"pytest", "py.test"}:
        return SafetyDecision(
            level="SAFE",
            reason="Routine Python/pytest experiment inside isolated project workspace.",
            command=cmd_str,
        )

    return SafetyDecision(
        level="CONFIRM",
        reason=f"Non-Python shell command '{exe_name}' requires confirmation.",
        command=cmd_str,
    )


def enforce_safety(
    decision: SafetyDecision,
    *,
    auto_approve: bool = False,
    confirmer: Callable[[SafetyDecision], bool] | None = None,
) -> None:
    """Enforce tiered safety decision. BLOCKED is never bypassed even with auto_approve=True."""
    if decision.level == "BLOCKED":
        raise SafetyBlockedError(decision.command, decision.reason, level="BLOCKED")
    if decision.level == "SAFE":
        return
    if auto_approve:
        return
    if confirmer is not None and confirmer(decision):
        return
    raise SafetyBlockedError(
        decision.command,
        f"{decision.reason} Pass --auto-approve to allow unattended execution.",
        level="CONFIRM",
    )
