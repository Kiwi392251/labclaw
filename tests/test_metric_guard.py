"""Tests for deterministic Experiment Metric Grounding Gate (`metric_guard.py`)."""

from __future__ import annotations

from labclaw.engine.metric_guard import audit_experiment_metrics


def test_metric_guard_allows_observed_rounded_and_percent_equivalent_values() -> None:
    exps = [
        {
            "exp_id": "exp_1",
            "status": "completed",
            "metrics": {"recall_acc": 0.908, "speedup": 2.95, "latency_ms": 21.8},
        }
    ]
    report = (
        "# Weekly Analysis\n\n"
        "Our quantized run achieved accuracy: 90.8% (recall = 0.91) with speedup 2.95x "
        "and latency 21.8 ms.\n"
        "Prior work reported 3.6x speedup [@li2024_snapkv].\n"
    )
    res = audit_experiment_metrics(report, exps)
    assert res.ok is True
    assert res.checked_claims >= 3
    assert res.grounded_claims == res.checked_claims
    assert res.violations == []


def test_metric_guard_flags_fabricated_metrics_and_zero_experiment_hallucinations() -> None:
    # 1) Completed experiment has 0.908, report fabricates 99.4% accuracy & 8.5x speedup
    exps = [{"exp_id": "exp_1", "status": "completed", "metrics": {"recall_acc": 0.908}}]
    bad_report = "Experiment results: accuracy = 99.4% and speedup: 8.5x on local test."
    res = audit_experiment_metrics(bad_report, exps)
    assert res.ok is False
    assert len(res.violations) == 2
    assert any("99.4%" in v for v in res.violations)
    assert any("8.5x" in v for v in res.violations)

    # 2) Zero completed experiments, yet report claims an experimental accuracy
    failed_only = [{"exp_id": "exp_fail", "status": "failed", "metrics": {}}]
    fake_report = "We observed accuracy: 92.3% across all runs."
    res_zero = audit_experiment_metrics(fake_report, failed_only)
    assert res_zero.ok is False
    assert any("zero completed experiments" in v for v in res_zero.violations)

    # 3) Numbers appearing in verified paper snippets are permitted
    res_with_ref = audit_experiment_metrics(
        "Baseline literature reports latency 14.5 ms on 16k inputs.",
        failed_only,
        allowed_reference_texts=["SnapKV reports latency 14.5 ms on 16k inputs."],
    )
    assert res_with_ref.ok is True
