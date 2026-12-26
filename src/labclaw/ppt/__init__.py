"""Academic group-meeting PPTX generation pipeline."""

from labclaw.ppt.aggregator import WeeklyEvidenceBundle, aggregate_weekly_evidence
from labclaw.ppt.planner import build_deterministic_deck_spec, plan_deck_spec, validate_deck_spec
from labclaw.ppt.renderer import render_deck_to_pptx
from labclaw.ppt.spec import DeckSpec, KPICard, SlideSpec

__all__ = [
    "DeckSpec",
    "KPICard",
    "SlideSpec",
    "WeeklyEvidenceBundle",
    "aggregate_weekly_evidence",
    "build_deterministic_deck_spec",
    "plan_deck_spec",
    "render_deck_to_pptx",
    "validate_deck_spec",
]
