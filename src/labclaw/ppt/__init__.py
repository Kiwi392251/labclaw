"""Academic group-meeting PPTX generation pipeline."""

from labclaw.ppt.aggregator import (
    CodeChangeEvidence,
    WeeklyEvidenceBundle,
    aggregate_weekly_evidence,
)
from labclaw.ppt.package import (
    DeckPackage,
    RenderOptions,
    apply_slide_edit,
    default_spec_path,
    load_deck_package,
    render_deck_package,
    save_deck_package,
)
from labclaw.ppt.planner import build_deterministic_deck_spec, plan_deck_spec, validate_deck_spec
from labclaw.ppt.renderer import render_deck_to_pptx
from labclaw.ppt.scanner import scan_project_directory
from labclaw.ppt.spec import DeckSpec, KPICard, SlideSpec
from labclaw.ppt.themes import DEFAULT_THEME, THEMES, VALID_THEME_NAMES, PPTTheme, resolve_theme

__all__ = [
    "CodeChangeEvidence",
    "DEFAULT_THEME",
    "DeckPackage",
    "DeckSpec",
    "KPICard",
    "PPTTheme",
    "RenderOptions",
    "SlideSpec",
    "THEMES",
    "VALID_THEME_NAMES",
    "WeeklyEvidenceBundle",
    "aggregate_weekly_evidence",
    "apply_slide_edit",
    "build_deterministic_deck_spec",
    "default_spec_path",
    "load_deck_package",
    "plan_deck_spec",
    "render_deck_package",
    "render_deck_to_pptx",
    "resolve_theme",
    "save_deck_package",
    "scan_project_directory",
    "validate_deck_spec",
]
