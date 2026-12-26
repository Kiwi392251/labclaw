"""Academic group-meeting PPTX generation pipeline."""

from labclaw.ppt.aggregator import (
    CodeChangeEvidence,
    WeeklyEvidenceBundle,
    aggregate_weekly_evidence,
)
from labclaw.ppt.planner import build_deterministic_deck_spec, plan_deck_spec, validate_deck_spec
from labclaw.ppt.renderer import render_deck_to_pptx
from labclaw.ppt.scanner import scan_project_directory
from labclaw.ppt.spec import DeckSpec, KPICard, SlideSpec

__all__ = [
    "CodeChangeEvidence",
    "DeckSpec",
    "KPICard",
    "SlideSpec",
    "WeeklyEvidenceBundle",
    "aggregate_weekly_evidence",
    "build_deterministic_deck_spec",
    "plan_deck_spec",
    "render_deck_to_pptx",
    "scan_project_directory",
    "validate_deck_spec",
]
