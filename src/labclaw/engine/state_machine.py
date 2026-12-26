"""Top-level staged research state machine with zero-waste resume and circuit breaking."""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from labclaw.db.repository import Repository
from labclaw.errors import (
    BudgetExceededError,
    NetworkInterruptedError,
    RemoteJobWaitingError,
    StepLimitExceededError,
)

PhaseHandler = Callable[[str, dict[str, Any]], dict[str, Any]]
RemoteReconciler = Callable[[str], None]


@dataclass
class RunOutcome:
    run_id: str
    status: str
    current_phase: str
    spent_usd: float
    max_budget_usd: float
    phase_outputs: dict[str, Any]
    message: str = ""
    current_step: int = 0
    max_steps: int = 40


class ResearchStateMachine:
    """Drives ordered research phases, persisting transitions atomically to SQLite."""

    def __init__(
        self,
        *,
        repo: Repository,
        phase_handlers: dict[str, PhaseHandler],
        remote_reconciler: RemoteReconciler | None = None,
    ) -> None:
        self.repo = repo
        self.phase_handlers = phase_handlers
        self.remote_reconciler = remote_reconciler

    def start_run(
        self,
        *,
        goal: str,
        target_phases: list[str],
        execution_target: str = "local",
        max_budget_usd: float = 2.0,
        max_steps: int = 40,
        config_snapshot: dict[str, Any] | None = None,
    ) -> RunOutcome:
        run = self.repo.create_run(
            goal=goal,
            target_phases=target_phases,
            execution_target=execution_target,
            max_budget_usd=max_budget_usd,
            max_steps=max_steps,
            config_snapshot=config_snapshot,
        )
        return self._drive(run["run_id"])

    def resume_run(
        self,
        run_id: str | None = None,
        *,
        new_max_budget_usd: float | None = None,
        new_max_steps: int | None = None,
        retry_failed: bool = False,
        skip_phase: bool = False,
    ) -> RunOutcome:
        run = (
            self.repo.get_run(run_id)
            if run_id
            else self.repo.get_latest_run(only_resumable=True)
        )
        if run is None:
            raise ValueError(
                f"No resumable run found{f' for {run_id}' if run_id else ''}."
            )
        if run["status"] == "completed":
            return RunOutcome(
                run_id=run["run_id"],
                status="completed",
                current_phase=run["current_phase"],
                spent_usd=float(run["spent_usd"]),
                max_budget_usd=float(run["max_budget_usd"]),
                current_step=int(run["current_step"]),
                max_steps=int(run["max_steps"]),
                phase_outputs={},
                message="Run already completed.",
            )
        if run["status"] == "failed" and not retry_failed and not skip_phase:
            raise ValueError(
                f"Run {run['run_id']} is in 'failed' state. Pass retry_failed=True (--retry-failed) or --skip-phase."
            )
        if new_max_budget_usd is not None or new_max_steps is not None:
            self.repo.raise_run_budget(
                run["run_id"],
                max_budget_usd=new_max_budget_usd,
                max_steps=new_max_steps,
            )
        if skip_phase:
            phases: list[str] = list(run["target_phases"])
            cur = str(run["current_phase"])
            if cur in phases:
                next_idx = phases.index(cur) + 1
                if next_idx < len(phases):
                    self.repo.update_run_status(
                        run["run_id"], status="running", current_phase=phases[next_idx]
                    )
                else:
                    self.repo.update_run_status(run["run_id"], status="completed")
                    fin = self.repo.get_run(run["run_id"])
                    assert fin is not None
                    return RunOutcome(
                        run_id=fin["run_id"],
                        status="completed",
                        current_phase=fin["current_phase"],
                        spent_usd=float(fin["spent_usd"]),
                        max_budget_usd=float(fin["max_budget_usd"]),
                        current_step=int(fin["current_step"]),
                        max_steps=int(fin["max_steps"]),
                        phase_outputs={},
                        message=f"Skipped final phase '{cur}'; run marked completed.",
                    )
        return self._drive(run["run_id"])

    def _drive(self, run_id: str) -> RunOutcome:
        run = self.repo.get_run(run_id)
        assert run is not None
        phases: list[str] = list(run["target_phases"])
        current_phase = str(run["current_phase"])
        start_idx = phases.index(current_phase) if current_phase in phases else 0
        outputs: dict[str, Any] = {}

        self.repo.update_run_status(run_id, status="running", current_phase=phases[start_idx])

        try:
            # First reconcile any active detached SSH jobs from before lid-close/disconnect
            if self.remote_reconciler is not None:
                self.remote_reconciler(run_id)

            for idx in range(start_idx, len(phases)):
                phase = phases[idx]
                self.repo.update_run_status(run_id, status="running", current_phase=phase)
                handler = self.phase_handlers.get(phase)
                if handler is None:
                    raise ValueError(f"No handler registered for phase '{phase}'")
                run_state = self.repo.get_run(run_id)
                assert run_state is not None
                outputs[phase] = handler(run_id, run_state)

                # Advance phase pointer immediately upon phase completion
                if idx + 1 < len(phases):
                    self.repo.update_run_status(
                        run_id, status="running", current_phase=phases[idx + 1]
                    )

            self.repo.update_run_status(run_id, status="completed", current_phase=phases[-1])
            final_run = self.repo.get_run(run_id)
            assert final_run is not None
            return RunOutcome(
                run_id=run_id,
                status="completed",
                current_phase=final_run["current_phase"],
                spent_usd=float(final_run["spent_usd"]),
                max_budget_usd=float(final_run["max_budget_usd"]),
                current_step=int(final_run["current_step"]),
                max_steps=int(final_run["max_steps"]),
                phase_outputs=outputs,
                message="All target phases completed.",
            )

        except BudgetExceededError as exc:
            self.repo.update_run_status(run_id, status="paused_budget")
            cur = self.repo.get_run(run_id)
            assert cur is not None
            return RunOutcome(
                run_id=run_id,
                status="paused_budget",
                current_phase=cur["current_phase"],
                spent_usd=float(cur["spent_usd"]),
                max_budget_usd=float(cur["max_budget_usd"]),
                current_step=int(cur["current_step"]),
                max_steps=int(cur["max_steps"]),
                phase_outputs=outputs,
                message=str(exc),
            )
        except StepLimitExceededError as exc:
            self.repo.update_run_status(run_id, status="paused_steps")
            cur = self.repo.get_run(run_id)
            assert cur is not None
            return RunOutcome(
                run_id=run_id,
                status="paused_steps",
                current_phase=cur["current_phase"],
                spent_usd=float(cur["spent_usd"]),
                max_budget_usd=float(cur["max_budget_usd"]),
                current_step=int(cur["current_step"]),
                max_steps=int(cur["max_steps"]),
                phase_outputs=outputs,
                message=str(exc),
            )
        except RemoteJobWaitingError as exc:
            self.repo.update_run_status(run_id, status="waiting_remote")
            cur = self.repo.get_run(run_id)
            assert cur is not None
            return RunOutcome(
                run_id=run_id,
                status="waiting_remote",
                current_phase=cur["current_phase"],
                spent_usd=float(cur["spent_usd"]),
                max_budget_usd=float(cur["max_budget_usd"]),
                current_step=int(cur["current_step"]),
                max_steps=int(cur["max_steps"]),
                phase_outputs=outputs,
                message=str(exc),
            )
        except NetworkInterruptedError as exc:
            self.repo.update_run_status(run_id, status="paused_network")
            cur = self.repo.get_run(run_id)
            assert cur is not None
            return RunOutcome(
                run_id=run_id,
                status="paused_network",
                current_phase=cur["current_phase"],
                spent_usd=float(cur["spent_usd"]),
                max_budget_usd=float(cur["max_budget_usd"]),
                current_step=int(cur["current_step"]),
                max_steps=int(cur["max_steps"]),
                phase_outputs=outputs,
                message=str(exc),
            )
        except KeyboardInterrupt:
            self.repo.update_run_status(run_id, status="paused_user")
            cur = self.repo.get_run(run_id)
            assert cur is not None
            return RunOutcome(
                run_id=run_id,
                status="paused_user",
                current_phase=cur["current_phase"],
                spent_usd=float(cur["spent_usd"]),
                max_budget_usd=float(cur["max_budget_usd"]),
                current_step=int(cur["current_step"]),
                max_steps=int(cur["max_steps"]),
                phase_outputs=outputs,
                message="Paused by user interrupt (Ctrl+C).",
            )
        except Exception as exc:
            self.repo.update_run_status(run_id, status="failed")
            self.repo.add_failure(
                run_id=run_id,
                category="code_error",
                summary=f"Unhandled error in phase '{self.repo.get_run(run_id)['current_phase']}': {exc}",
                raw_traceback=traceback.format_exc(),
            )
            cur = self.repo.get_run(run_id)
            assert cur is not None
            return RunOutcome(
                run_id=run_id,
                status="failed",
                current_phase=cur["current_phase"],
                spent_usd=float(cur["spent_usd"]),
                max_budget_usd=float(cur["max_budget_usd"]),
                current_step=int(cur["current_step"]),
                max_steps=int(cur["max_steps"]),
                phase_outputs=outputs,
                message=str(exc),
            )
