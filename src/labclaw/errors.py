"""Domain exception hierarchy for labclaw."""

from __future__ import annotations


class LabClawError(Exception):
    """Base error for all labclaw domain failures."""


class WorkspaceNotFoundError(LabClawError):
    """Raised when no .labclaw workspace exists in current or parent directories."""


class ConfigError(LabClawError):
    """Raised on invalid or incomplete configuration."""


class BudgetExceededError(LabClawError):
    """Raised when a run hits or would exceed its configured USD budget cap."""

    def __init__(self, run_id: str, spent_usd: float, max_budget_usd: float, detail: str = "") -> None:
        self.run_id = run_id
        self.spent_usd = spent_usd
        self.max_budget_usd = max_budget_usd
        self.detail = detail
        msg = (
            f"Budget circuit-breaker triggered for run {run_id}: "
            f"spent ${spent_usd:.4f} >= limit ${max_budget_usd:.4f}"
        )
        if detail:
            msg = f"{msg} ({detail})"
        super().__init__(msg)


class StepLimitExceededError(LabClawError):
    """Raised when a run reaches its configured step ceiling."""

    def __init__(self, run_id: str, current_step: int, max_steps: int) -> None:
        self.run_id = run_id
        self.current_step = current_step
        self.max_steps = max_steps
        super().__init__(
            f"Step circuit-breaker triggered for run {run_id}: "
            f"step {current_step} >= limit {max_steps}"
        )


class NetworkInterruptedError(LabClawError):
    """Raised on transient network drops, timeouts, or sleep-induced disconnects."""

    def __init__(self, message: str, *, cause: Exception | None = None) -> None:
        self.cause = cause
        super().__init__(message)


class LLMProviderError(LabClawError):
    """Raised when an LLM API returns a non-retryable or exhausted error."""

    def __init__(self, provider: str, message: str, *, status_code: int | None = None) -> None:
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"[{provider}] {message}")


class CitationViolationError(LabClawError):
    """Raised when generated content references unverified papers or ungrounded claims."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        super().__init__("Citation verification failed: " + "; ".join(violations))


class SafetyBlockedError(LabClawError):
    """Raised when the execution safety policy blocks a command or path."""

    def __init__(self, command: str, reason: str, *, level: str = "BLOCKED") -> None:
        self.command = command
        self.reason = reason
        self.level = level
        super().__init__(f"Safety policy ({level}) blocked command: {reason}")


class ExecutionError(LabClawError):
    """Raised when a local or remote execution fails to launch or sync."""

    def __init__(self, message: str, *, exit_code: int | None = None, stderr: str = "") -> None:
        self.exit_code = exit_code
        self.stderr = stderr
        super().__init__(message)


class RemoteJobWaitingError(LabClawError):
    """Raised when a detached SSH job is still running or unreachable after disconnect."""

    def __init__(self, job_id: str, ssh_host: str, remote_dir: str, reason: str = "") -> None:
        self.job_id = job_id
        self.ssh_host = ssh_host
        self.remote_dir = remote_dir
        self.reason = reason
        msg = f"Remote SSH job {job_id} on {ssh_host} ({remote_dir}) is still active"
        if reason:
            msg = f"{msg}: {reason}"
        super().__init__(msg)
