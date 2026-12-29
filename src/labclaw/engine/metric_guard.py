"""Deterministic Experiment Metric Grounding Gate (prevents fabricated experiment numbers)."""

from __future__ import annotations

import contextlib
import math
import re
from typing import Any

from pydantic import BaseModel, Field

_METRIC_CLAIM_RE = re.compile(
    r"(?P<label>"
    r"accuracy|acc|hit[_\s-]?rate|recall|precision|f1(?:[_\s-]?score)?|auc|roc[_\s-]?auc|"
    r"perplexity|ppl|bleu|rouge|loss|mse|mae|rmse|latency|throughput|speedup|memory|"
    r"准确率|精度|召回率?|延迟|吞吐|加速比?|损失"
    r")"
    r"\s*(?:[:=≈~]|is|of|reached|attained|achieved|为|达|达到|提升至|降至)?\s*"
    r"(?P<value>-?\d+(?:\.\d+)?)(?P<unit>%|(?:x|ms|s|gb|mb|tok/s)\b)?",
    re.IGNORECASE,
)

_REVERSE_METRIC_CLAIM_RE = re.compile(
    r"(?P<value>-?\d+(?:\.\d+)?)(?P<unit>%|(?:x|ms|gb|mb|tok/s)\b)\s*(?:的)?\s*"
    r"(?P<label>"
    r"accuracy|acc|recall|precision|f1(?:[_\s-]?score)?|bleu|rouge|"
    r"latency|throughput|speedup|memory|准确率|精度|召回率?|延迟|吞吐|加速比?"
    r")",
    re.IGNORECASE,
)

_CITE_OR_META_LINE_RE = re.compile(r"\[@[A-Za-z0-9_.-]+\]|\bDOI:|\barXiv:|https?://", re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


class MetricAuditResult(BaseModel):
    """Outcome of checking prose/slides against real observed experiment metrics."""

    ok: bool
    checked_claims: int = 0
    grounded_claims: int = 0
    violations: list[str] = Field(default_factory=list)


def _collect_numeric_values(obj: Any, sink: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            sink.append(float(obj))
        return
    if isinstance(obj, str):
        s = obj.strip().rstrip("%xX")
        try:
            v = float(s)
            if math.isfinite(v):
                sink.append(v)
        except ValueError:
            return
        return
    if isinstance(obj, dict):
        for val in obj.values():
            _collect_numeric_values(val, sink)
    elif isinstance(obj, list):
        for item in obj:
            _collect_numeric_values(item, sink)


def _value_matches_observed(val: float, unit: str, observed: list[float]) -> bool:
    candidates = [val]
    if unit == "%":
        candidates.append(val / 100.0)
    elif 0.0 < val <= 1.0:
        candidates.append(val * 100.0)

    for obs in observed:
        obs_variants = [obs]
        if 0.0 < obs <= 1.0:
            obs_variants.append(obs * 100.0)
        for c in candidates:
            for o in obs_variants:
                tol = max(0.015, abs(o) * 0.02)
                if abs(c - o) <= tol:
                    return True
    return False


def audit_experiment_metrics(
    text: str,
    experiments: list[dict[str, Any]],
    *,
    allowed_reference_texts: list[str] | None = None,
) -> MetricAuditResult:
    """Verify that experimental metric numbers cited in text are grounded in completed experiments."""
    completed = [e for e in experiments if str(e.get("status", "")) == "completed"]
    observed: list[float] = []
    for exp in completed:
        _collect_numeric_values(exp.get("metrics") or {}, observed)

    ref_nums: list[float] = []
    for ref_txt in allowed_reference_texts or []:
        for m in _NUM_RE.findall(ref_txt):
            with contextlib.suppress(ValueError):
                ref_nums.append(float(m))

    violations: list[str] = []
    checked = 0
    grounded = 0
    in_code_block = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block or not line or line.startswith("#"):
            continue
        if _CITE_OR_META_LINE_RE.search(line):
            continue

        matched_spans: list[tuple[int, int]] = []
        matches = list(_METRIC_CLAIM_RE.finditer(line))
        for m in matches:
            matched_spans.append(m.span())
        for rm in _REVERSE_METRIC_CLAIM_RE.finditer(line):
            rs, re_ = rm.span()
            if not any(not (re_ <= s or rs >= e) for s, e in matched_spans):
                matches.append(rm)
                matched_spans.append((rs, re_))

        for match in matches:
            label = match.group("label").strip()
            val_str = match.group("value")
            unit = (match.group("unit") or "").lower()
            try:
                val = float(val_str)
            except ValueError:
                continue

            # Ignore trivial ordinal/placeholder counts like "0" when reporting no results
            if val == 0.0 and not observed:
                continue

            checked += 1
            if _value_matches_observed(val, unit, observed) or (
                ref_nums and _value_matches_observed(val, unit, ref_nums)
            ):
                grounded += 1
            elif not completed:
                violations.append(
                    f"Unverified experimental metric '{label} {val_str}{unit}' reported with zero completed experiments."
                )
            else:
                violations.append(
                    f"Experimental metric '{label} {val_str}{unit}' does not match any recorded value in completed experiments."
                )

    return MetricAuditResult(
        ok=len(violations) == 0,
        checked_claims=checked,
        grounded_claims=grounded,
        violations=violations,
    )
