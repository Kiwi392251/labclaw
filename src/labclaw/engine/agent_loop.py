"""Checkpointed, resumable bounded agent sub-loop backed by SQLite."""

from __future__ import annotations

import time
from collections.abc import Callable

from labclaw.db.repository import Repository
from labclaw.engine.tools import ToolRegistry
from labclaw.errors import (
    BudgetExceededError,
    NetworkInterruptedError,
    RemoteJobWaitingError,
    SafetyBlockedError,
    StepLimitExceededError,
)
from labclaw.llm.base import LLMClient
from labclaw.llm.budget import BudgetGuard
from labclaw.llm.types import Message, ToolCall


class ResumableAgentLoop:
    """Executes a bounded tool-calling loop inside one phase with step-level SQLite checkpoints."""

    def __init__(
        self,
        *,
        repo: Repository,
        run_id: str,
        phase: str,
        llm: LLMClient,
        budget: BudgetGuard,
        tools: ToolRegistry,
        max_turns: int = 12,
        graceful_wrap_up: bool = True,
        on_event: Callable[[str, dict], None] | None = None,
    ) -> None:
        self.repo = repo
        self.run_id = run_id
        self.phase = phase
        self.llm = llm
        self.budget = budget
        self.tools = tools
        self.max_turns = max_turns
        self.graceful_wrap_up = graceful_wrap_up
        self.on_event = on_event

    def _emit(self, event: str, data: dict) -> None:
        if self.on_event is not None:
            self.on_event(event, data)

    def _load_messages(self) -> list[Message]:
        rows = self.repo.list_messages(self.run_id, self.phase)
        return [Message.model_validate(r["content"]) for r in rows]

    def _persist_message(self, msg: Message, step_id: str | None = None) -> None:
        self.repo.append_message(
            run_id=self.run_id,
            phase=self.phase,
            role=msg.role,
            content=msg.model_dump(mode="json"),
            step_id=step_id,
        )

    def _pending_tool_calls(self, messages: list[Message]) -> list[ToolCall]:
        """Detect assistant tool calls whose tool results have not yet been persisted."""
        last_assistant_idx: int | None = None
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].role == "assistant":
                last_assistant_idx = idx
                break
        if last_assistant_idx is None:
            return []
        assistant_msg = messages[last_assistant_idx]
        if not assistant_msg.tool_calls:
            return []
        completed_ids = {
            m.tool_call_id
            for m in messages[last_assistant_idx + 1 :]
            if m.role == "tool" and m.tool_call_id
        }
        return [tc for tc in assistant_msg.tool_calls if tc.id not in completed_ids]

    def _execute_tool_calls(self, tool_calls: list[ToolCall], messages: list[Message]) -> None:
        for tc in tool_calls:
            idem_key = f"{self.phase}:tool:{tc.id}"
            existing = self.repo.find_completed_step_by_key(self.run_id, idem_key)
            if existing is not None:
                # Step completed earlier but tool message might not have been appended
                out_str = self.tools.serialize_output(existing["output"])
                tool_msg = Message(
                    role="tool",
                    content=out_str,
                    tool_call_id=tc.id,
                    name=tc.name,
                )
                self._persist_message(tool_msg, step_id=existing["step_id"])
                messages.append(tool_msg)
                continue

            step = self.repo.start_step(
                run_id=self.run_id,
                phase=self.phase,
                step_type="tool_call",
                idempotency_key=idem_key,
                input_data={"name": tc.name, "arguments": tc.arguments},
            )
            t0 = time.monotonic()
            try:
                ok, payload = self.tools.invoke(tc.name, tc.arguments)
            except (NetworkInterruptedError, RemoteJobWaitingError) as exc:
                self.repo.fail_step(step["step_id"], str(exc), interrupted=True)
                raise
            except SafetyBlockedError as exc:
                # Surface safety block back to the LLM so it can adjust instead of crashing
                payload = {"error": str(exc), "safety_blocked": True}
                ok = False
            except Exception as exc:
                self.repo.fail_step(step["step_id"], str(exc), interrupted=False)
                payload = {"error": f"Tool '{tc.name}' raised {type(exc).__name__}: {exc}"}
                ok = False

            duration_ms = int((time.monotonic() - t0) * 1000)
            out_str = self.tools.serialize_output(payload)
            if ok:
                self.repo.complete_step(
                    step["step_id"],
                    output_data=payload,
                    duration_ms=duration_ms,
                )
            else:
                self.repo.complete_step(
                    step["step_id"],
                    output_data=payload,
                    duration_ms=duration_ms,
                )

            tool_msg = Message(
                role="tool",
                content=out_str,
                tool_call_id=tc.id,
                name=tc.name,
            )
            self._persist_message(tool_msg, step_id=step["step_id"])
            messages.append(tool_msg)
            self._emit("tool_done", {"phase": self.phase, "tool": tc.name, "ok": ok})

    def run(self, *, system_prompt: str, user_prompt: str) -> str:
        """Run or resume the phase loop until the assistant emits a final response."""
        # If the phase already completed cleanly in a previous run, return its cached output.
        done_key = f"{self.phase}:phase_complete"
        done_step = self.repo.find_completed_step_by_key(self.run_id, done_key)
        if done_step is not None and isinstance(done_step.get("output"), dict):
            return str(done_step["output"].get("final_content", ""))

        messages = self._load_messages()
        if not messages:
            sys_msg = Message(role="system", content=system_prompt)
            usr_msg = Message(role="user", content=user_prompt)
            self._persist_message(sys_msg)
            self._persist_message(usr_msg)
            messages = [sys_msg, usr_msg]

        # If we resumed right after an assistant response with unexecuted tool calls, finish them first!
        pending = self._pending_tool_calls(messages)
        if pending:
            self._execute_tool_calls(pending, messages)
        elif messages and messages[-1].role == "assistant" and not messages[-1].tool_calls:
            # Phase already received a final non-tool assistant reply before crash
            return messages[-1].content

        tool_defs = self.tools.definitions()
        total_assistant_turns = sum(1 for m in messages if m.role == "assistant")
        # Track turns per invocation so `labclaw resume --max-steps` ALWAYS gets a fresh turn window
        # (never deadlocking against cumulative historical messages in SQLite).
        turns_this_invocation = 0

        while turns_this_invocation < self.max_turns:
            self.budget.preflight_check(self.llm.model, messages)

            is_wrap_up_turn = (
                self.graceful_wrap_up
                and self.max_turns >= 2
                and turns_this_invocation == self.max_turns - 1
                and bool(tool_defs)
            )
            if is_wrap_up_turn:
                wrap_msg = Message(
                    role="user",
                    content=(
                        "[labclaw system notice] You have reached the final turn for this phase. "
                        "Do NOT call any more tools. Concisely summarize all verified results, "
                        "observed metrics, and recorded failures so the workflow can advance cleanly."
                    ),
                )
                self._persist_message(wrap_msg)
                messages.append(wrap_msg)

            turn_idx = total_assistant_turns + 1
            step = self.repo.start_step(
                run_id=self.run_id,
                phase=self.phase,
                step_type="llm_call",
                idempotency_key=f"{self.phase}:llm:turn:{turn_idx}",
                input_data={"model": self.llm.model, "message_count": len(messages)},
            )
            t0 = time.monotonic()
            try:
                active_tools = None if is_wrap_up_turn else (tool_defs or None)
                response = self.llm.complete(messages, tools=active_tools)
            except NetworkInterruptedError as exc:
                self.repo.fail_step(step["step_id"], str(exc), interrupted=True)
                raise
            except Exception as exc:
                self.repo.fail_step(step["step_id"], str(exc), interrupted=False)
                raise

            duration_ms = int((time.monotonic() - t0) * 1000)

            assistant_msg = Message(
                role="assistant",
                content=response.content,
                tool_calls=[] if is_wrap_up_turn else response.tool_calls,
            )
            # Commit assistant message & step BEFORE post-flight budget exception can fire,
            # guaranteeing zero wasted spend on resume!
            self._persist_message(assistant_msg, step_id=step["step_id"])
            messages.append(assistant_msg)
            total_assistant_turns += 1
            turns_this_invocation += 1
            self.repo.increment_run_step(self.run_id)

            try:
                call_cost, total_spent = self.budget.record_and_check_postflight(
                    step_id=step["step_id"],
                    provider=response.provider,
                    model=response.model,
                    usage=response.usage,
                )
            except BudgetExceededError:
                # Still mark step completed with accurate usage before pausing run
                self.repo.complete_step(
                    step["step_id"],
                    output_data={
                        "content": response.content,
                        "tool_calls": [tc.model_dump() for tc in assistant_msg.tool_calls],
                    },
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    duration_ms=duration_ms,
                )
                raise

            self.repo.complete_step(
                step["step_id"],
                output_data={
                    "content": response.content,
                    "tool_calls": [tc.model_dump() for tc in assistant_msg.tool_calls],
                },
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                cost_usd=call_cost,
                duration_ms=duration_ms,
            )
            self._emit(
                "llm_done",
                {
                    "phase": self.phase,
                    "turn": turn_idx,
                    "cost_usd": call_cost,
                    "spent_usd": total_spent,
                    "tool_calls": len(assistant_msg.tool_calls),
                },
            )

            if assistant_msg.tool_calls:
                self._execute_tool_calls(assistant_msg.tool_calls, messages)
                continue

            # Final assistant turn reached; checkpoint phase completion
            comp_step = self.repo.start_step(
                run_id=self.run_id,
                phase=self.phase,
                step_type="verification",
                idempotency_key=done_key,
            )
            self.repo.complete_step(
                comp_step["step_id"],
                output_data={"final_content": response.content},
            )
            return response.content

        run_row = self.repo.get_run(self.run_id)
        cur_step = int(run_row["current_step"]) if run_row else total_assistant_turns
        max_st = int(run_row["max_steps"]) if run_row else self.max_turns
        raise StepLimitExceededError(self.run_id, cur_step, max_st)
