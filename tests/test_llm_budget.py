"""Phase 1 tests: OpenAI/Anthropic pure-httpx adapters, pricing, budget circuit-breaker, and zero-waste resume."""

from __future__ import annotations

import json

import httpx
import pytest

from labclaw.config import LLMModelConfig, PricingOverride
from labclaw.db import Repository
from labclaw.engine import ResearchStateMachine, ResumableAgentLoop, ToolRegistry
from labclaw.errors import NetworkInterruptedError
from labclaw.llm import (
    AnthropicAdapter,
    BudgetGuard,
    LLMResponse,
    Message,
    OpenAICompatAdapter,
    TokenUsage,
    ToolCall,
    ToolDef,
    calculate_cost,
)


def test_openai_compat_adapter_parses_tool_calls_and_cached_usage() -> None:
    captured_payload: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_papers",
                                        "arguments": '{"query": "sparse attention"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 200,
                    "prompt_tokens_details": {"cached_tokens": 400},
                },
            },
        )

    cfg = LLMModelConfig(provider="openai_compat", model="gpt-4o-mini")
    adapter = OpenAICompatAdapter(
        cfg,
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        retry_base_delay=0.0,
    )
    resp = adapter.complete(
        [Message(role="user", content="Find papers")],
        tools=[ToolDef(name="search_papers", description="Search", parameters={"type": "object"})],
    )
    assert captured_payload["model"] == "gpt-4o-mini"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "search_papers"
    assert resp.tool_calls[0].arguments == {"query": "sparse attention"}
    assert resp.usage.prompt_tokens == 1000
    assert resp.usage.cached_tokens == 400
    cost, src = calculate_cost(resp.model, resp.usage)
    assert src == "builtin"
    # (600 * 0.15 + 400 * 0.075 + 200 * 0.60) / 1e6 = (90 + 30 + 120) / 1e6 = 0.00024
    assert cost == pytest.approx(0.00024)


def test_anthropic_adapter_serializes_system_and_parses_tool_use() -> None:
    captured_payload: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        assert request.headers["x-api-key"] == "ant-key"
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet-4-20250514",
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": "Searching literature..."},
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "search_papers",
                        "input": {"query": "kv cache"},
                    },
                ],
                "usage": {
                    "input_tokens": 500,
                    "cache_read_input_tokens": 500,
                    "output_tokens": 100,
                },
            },
        )

    cfg = LLMModelConfig(provider="anthropic", model="claude-sonnet-4")
    adapter = AnthropicAdapter(
        cfg,
        api_key="ant-key",
        transport=httpx.MockTransport(handler),
        retry_base_delay=0.0,
    )
    resp = adapter.complete(
        [
            Message(role="system", content="Be rigorous."),
            Message(role="user", content="Find kv cache papers"),
        ],
        tools=[ToolDef(name="search_papers", description="Search", parameters={"type": "object"})],
    )
    assert captured_payload["system"] == "Be rigorous."
    assert resp.content == "Searching literature..."
    assert resp.tool_calls[0].id == "toolu_01"
    assert resp.usage.prompt_tokens == 1000
    assert resp.usage.cached_tokens == 500


def test_network_error_maps_to_network_interrupted() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Wi-Fi dropped", request=request)

    cfg = LLMModelConfig(provider="openai_compat", model="gpt-4o-mini", max_retries=2)
    adapter = OpenAICompatAdapter(
        cfg,
        api_key="k",
        transport=httpx.MockTransport(failing_handler),
        retry_base_delay=0.0,
    )
    with pytest.raises(NetworkInterruptedError):
        adapter.complete([Message(role="user", content="hello")])


class ScriptedLLM:
    """Deterministic test double emitting scripted responses or injected faults."""

    provider = "openai_compat"
    model = "custom-test-model"

    def __init__(self, script: list[LLMResponse | Exception]) -> None:
        self._script = list(script)
        self.call_count = 0

    def complete(self, messages, *, tools=None, json_mode=False) -> LLMResponse:
        self.call_count += 1
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_zero_waste_resume_across_network_drop_and_budget_pause(repo: Repository) -> None:
    overrides = {
        "custom-test-model": PricingOverride(input_per_1m=100.0, output_per_1m=100.0)
    }
    tool_invocations = 0
    registry = ToolRegistry()

    def fake_tool(args: dict) -> dict:
        nonlocal tool_invocations
        tool_invocations += 1
        return {"papers_found": 3, "query": args.get("q")}

    registry.register(
        name="search",
        description="fake search",
        parameters={"type": "object", "properties": {"q": {"type": "string"}}},
        handler=fake_tool,
    )

    # Turn 1 costs $0.06 (300 in + 300 out @ $100/1M), requests tool call
    # Turn 2 fails with NetworkInterruptedError (lid closed / Wi-Fi drop)
    # After resume #1: Turn 2 succeeds costing $0.06 -> total $0.12 >= $0.10 cap -> PAUSED_BUDGET
    #   (note: Turn 2 requested a second tool call; after raising budget, Turn 2 is NOT repeated!)
    # After resume #2 with budget $0.50: executes Turn 2's pending tool call and runs Turn 3 final!
    llm = ScriptedLLM(
        [
            LLMResponse(
                content="Calling search",
                tool_calls=[ToolCall(id="tc_1", name="search", arguments={"q": "sparse"})],
                usage=TokenUsage(prompt_tokens=300, completion_tokens=300),
                model="custom-test-model",
                provider="openai_compat",
            ),
            NetworkInterruptedError("Laptop closed"),
            LLMResponse(
                content="Calling second search",
                tool_calls=[ToolCall(id="tc_2", name="search", arguments={"q": "quant"})],
                usage=TokenUsage(prompt_tokens=300, completion_tokens=300),
                model="custom-test-model",
                provider="openai_compat",
            ),
            LLMResponse(
                content="Final grounded synthesis complete.",
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=200, completion_tokens=100),
                model="custom-test-model",
                provider="openai_compat",
            ),
        ]
    )

    def phase_handler(run_id: str, run_state: dict) -> dict:
        loop = ResumableAgentLoop(
            repo=repo,
            run_id=run_id,
            phase="literature",
            llm=llm,
            budget=BudgetGuard(repo, run_id, overrides),
            tools=registry,
        )
        return {"text": loop.run(system_prompt="sys", user_prompt="goal")}

    sm = ResearchStateMachine(repo=repo, phase_handlers={"literature": phase_handler})

    # Run 1: Turn 1 + tool tc_1 complete, Turn 2 hits network drop
    out1 = sm.start_run(goal="Test resume", target_phases=["literature"], max_budget_usd=0.10)
    assert out1.status == "paused_network"
    assert llm.call_count == 2
    assert tool_invocations == 1
    assert out1.spent_usd == pytest.approx(0.06)

    # Resume 1: Does NOT repeat Turn 1 or tc_1! Retries Turn 2 -> trips PAUSED_BUDGET at $0.12
    out2 = sm.resume_run(out1.run_id)
    assert out2.status == "paused_budget"
    assert llm.call_count == 3
    assert tool_invocations == 1  # tc_1 was NOT re-run; tc_2 waits until budget raised
    assert out2.spent_usd == pytest.approx(0.12)

    # Resume 2 with raised budget: runs pending tc_2 (without repeating Turn 2!) + Turn 3 -> completed
    out3 = sm.resume_run(out1.run_id, new_max_budget_usd=0.50)
    assert out3.status == "completed"
    assert out3.phase_outputs["literature"]["text"] == "Final grounded synthesis complete."
    assert llm.call_count == 4  # Strictly 4 total attempts (including the 1 dropped attempt)
    assert tool_invocations == 2  # tc_1 + tc_2 each executed exactly ONCE
    assert out3.spent_usd == pytest.approx(0.15)


def test_openai_compat_sse_streaming_reassembles_chunked_tool_calls_and_usage() -> None:
    captured_payload: dict = {}

    def sse_handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        sse_body = (
            'data: {"model":"glm-5.3-flash","choices":[{"delta":{"content":"Running "},"finish_reason":null}]}\n\n'
            'data: {"model":"glm-5.3-flash","choices":[{"delta":{"content":"now.","tool_calls":[{"index":0,"id":"call_s1","function":{"name":"run_exp","arguments":"{\\"x\\":"}}]},"finish_reason":null}]}\n\n'
            'data: {"model":"glm-5.3-flash","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":" 42}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":150,"completion_tokens":45}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse_body, headers={"content-type": "text/event-stream"})

    cfg = LLMModelConfig(
        provider="openai_compat",
        model="glm-5.3-flash",
        stream=True,
        max_tokens=4096,
        extra_body={"reasoning_effort": "low"},
    )
    adapter = OpenAICompatAdapter(
        cfg,
        api_key="test-key",
        transport=httpx.MockTransport(sse_handler),
        retry_base_delay=0.0,
    )
    resp = adapter.complete([Message(role="user", content="Run it")])
    assert captured_payload["stream"] is True
    assert captured_payload["max_tokens"] == 4096
    assert captured_payload["reasoning_effort"] == "low"
    assert resp.content == "Running now."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_s1"
    assert resp.tool_calls[0].name == "run_exp"
    assert resp.tool_calls[0].arguments == {"x": 42}
    assert resp.usage.prompt_tokens == 150
    assert resp.usage.completion_tokens == 45


def test_step_limit_sets_paused_steps_and_resumes_without_deadlock(repo: Repository) -> None:
    """Regression test: hitting turn/step cap must report `paused_steps` and genuinely resume (no deadlock)."""
    registry = ToolRegistry()
    registry.register(
        name="try_exp",
        description="fake exp",
        parameters={"type": "object", "properties": {}},
        handler=lambda args: {"status": "failed"},
    )

    llm = ScriptedLLM(
        [
            LLMResponse(
                content="Attempt 1",
                tool_calls=[ToolCall(id="e1", name="try_exp", arguments={})],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=50),
                model="gpt-4o-mini",
                provider="openai_compat",
            ),
            LLMResponse(
                content="Attempt 2",
                tool_calls=[ToolCall(id="e2", name="try_exp", arguments={})],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=50),
                model="gpt-4o-mini",
                provider="openai_compat",
            ),
            LLMResponse(
                content="Converged on resume!",
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=50),
                model="gpt-4o-mini",
                provider="openai_compat",
            ),
        ]
    )

    def exp_phase(run_id: str, run_state: dict) -> dict:
        loop = ResumableAgentLoop(
            repo=repo,
            run_id=run_id,
            phase="experiment",
            llm=llm,
            budget=BudgetGuard(repo, run_id),
            tools=registry,
            max_turns=2,
            graceful_wrap_up=False,
        )
        return {"text": loop.run(system_prompt="sys", user_prompt="goal")}

    sm = ResearchStateMachine(repo=repo, phase_handlers={"experiment": exp_phase})

    out1 = sm.start_run(goal="Step pause test", target_phases=["experiment"], max_steps=2)
    assert out1.status == "paused_steps"  # NOT paused_budget!
    assert out1.current_step == 2
    assert out1.max_steps == 2

    # Raising max_steps and resuming MUST grant a fresh turn window and complete (zero deadlock)
    out2 = sm.resume_run(out1.run_id, new_max_steps=10)
    assert out2.status == "completed"
    assert out2.phase_outputs["experiment"]["text"] == "Converged on resume!"
    assert llm.call_count == 3


def test_resume_skip_phase_advances_past_stuck_phase(repo: Repository) -> None:
    """Regression test: `resume --skip-phase` salvages prior phases and runs analyze cleanly."""
    registry = ToolRegistry()
    registry.register(
        name="loop_tool",
        description="always loops",
        parameters={"type": "object", "properties": {}},
        handler=lambda args: {"ok": False},
    )

    llm = ScriptedLLM(
        [
            LLMResponse(
                content="Looping",
                tool_calls=[ToolCall(id="l1", name="loop_tool", arguments={})],
                usage=TokenUsage(prompt_tokens=50, completion_tokens=20),
                model="gpt-4o-mini",
                provider="openai_compat",
            )
        ]
    )

    def stuck_exp(run_id: str, run_state: dict) -> dict:
        loop = ResumableAgentLoop(
            repo=repo,
            run_id=run_id,
            phase="experiment",
            llm=llm,
            budget=BudgetGuard(repo, run_id),
            tools=registry,
            max_turns=1,
            graceful_wrap_up=False,
        )
        return {"text": loop.run(system_prompt="sys", user_prompt="goal")}

    analyze_called = {"ok": False}

    def analyze_phase(run_id: str, run_state: dict) -> dict:
        analyze_called["ok"] = True
        return {"report": "salvaged"}

    sm = ResearchStateMachine(
        repo=repo,
        phase_handlers={"experiment": stuck_exp, "analyze": analyze_phase},
    )
    out1 = sm.start_run(goal="Skip test", target_phases=["experiment", "analyze"], max_steps=10)
    assert out1.status == "paused_steps"

    out2 = sm.resume_run(out1.run_id, skip_phase=True)
    assert out2.status == "completed"
    assert analyze_called["ok"] is True


def test_graceful_wrap_up_forces_clean_summary_on_final_turn(repo: Repository) -> None:
    """When graceful_wrap_up=True, the final turn disables tools so the phase concludes cleanly."""
    seen_tools: list[bool] = []

    class ToolSpyLLM:
        provider = "openai_compat"
        model = "gpt-4o-mini"

        def __init__(self) -> None:
            self.n = 0

        def complete(self, messages, *, tools=None, json_mode=False) -> LLMResponse:
            self.n += 1
            seen_tools.append(bool(tools))
            if self.n < 3:
                return LLMResponse(
                    content=f"Retry {self.n}",
                    tool_calls=[ToolCall(id=f"r{self.n}", name="t", arguments={})],
                    usage=TokenUsage(prompt_tokens=50, completion_tokens=20),
                    model="gpt-4o-mini",
                    provider="openai_compat",
                )
            return LLMResponse(
                content="Wrapped up honestly with logged failures.",
                tool_calls=[],
                usage=TokenUsage(prompt_tokens=50, completion_tokens=20),
                model="gpt-4o-mini",
                provider="openai_compat",
            )

    registry = ToolRegistry()
    registry.register(name="t", description="t", parameters={"type": "object"}, handler=lambda a: {"ok": False})
    run = repo.create_run(goal="Wrap up", target_phases=["experiment"], max_steps=10)
    loop = ResumableAgentLoop(
        repo=repo,
        run_id=run["run_id"],
        phase="experiment",
        llm=ToolSpyLLM(),
        budget=BudgetGuard(repo, run["run_id"]),
        tools=registry,
        max_turns=3,
        graceful_wrap_up=True,
    )
    final = loop.run(system_prompt="sys", user_prompt="go")
    assert "Wrapped up honestly" in final
    assert seen_tools == [True, True, False]  # Final turn explicitly passed tools=None!
