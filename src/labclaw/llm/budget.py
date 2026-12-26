"""Budget circuit-breaker with pre-flight cap checks and exact post-flight ledger accounting."""

from __future__ import annotations

from labclaw.config import PricingOverride
from labclaw.db.repository import Repository
from labclaw.errors import BudgetExceededError, StepLimitExceededError
from labclaw.llm.pricing import calculate_cost, estimate_min_input_cost
from labclaw.llm.types import Message, TokenUsage


class BudgetGuard:
    """Enforces USD budget and step limits against SQLite `runs` and `budget_ledger`."""

    def __init__(
        self,
        repo: Repository,
        run_id: str,
        pricing_overrides: dict[str, PricingOverride] | None = None,
    ) -> None:
        self.repo = repo
        self.run_id = run_id
        self.pricing_overrides = pricing_overrides or {}

    def preflight_check(self, model: str, messages: list[Message]) -> None:
        """Abort before calling the LLM if budget or step cap is already exhausted."""
        run = self.repo.get_run(self.run_id)
        if run is None:
            raise ValueError(f"Unknown run_id: {self.run_id}")
        current_step = int(run["current_step"])
        max_steps = int(run["max_steps"])
        if current_step >= max_steps:
            raise StepLimitExceededError(self.run_id, current_step, max_steps)

        spent = float(run["spent_usd"])
        cap = float(run["max_budget_usd"])
        if spent >= cap:
            raise BudgetExceededError(self.run_id, spent, cap, "budget already reached before call")

        min_est = estimate_min_input_cost(model, messages, self.pricing_overrides)
        if min_est > 0.0 and (spent + min_est) > cap:
            raise BudgetExceededError(
                self.run_id,
                spent + min_est,
                cap,
                f"estimated input cost ${min_est:.4f} exceeds remaining ${(cap - spent):.4f}",
            )

    def record_and_check_postflight(
        self,
        *,
        step_id: str | None,
        provider: str,
        model: str,
        usage: TokenUsage,
    ) -> tuple[float, float]:
        """Record exact cost to SQLite and trip circuit-breaker if cap is reached."""
        cost_usd, source = calculate_cost(model, usage, self.pricing_overrides)
        new_total = self.repo.record_budget_entry(
            run_id=self.run_id,
            step_id=step_id,
            provider=provider,
            model=model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cached_tokens=usage.cached_tokens,
            cost_usd=cost_usd,
            pricing_source=source,
        )
        run = self.repo.get_run(self.run_id)
        assert run is not None
        cap = float(run["max_budget_usd"])
        if new_total >= cap:
            raise BudgetExceededError(
                self.run_id,
                new_total,
                cap,
                "post-flight spend reached budget ceiling (latest step safely saved)",
            )
        return cost_usd, new_total
