"""Self-contained editable DeckPackage persistence (`*.spec.json`) and guarded surgical slide editing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from labclaw.db.repository import Repository
from labclaw.ppt.aggregator import WeeklyEvidenceBundle
from labclaw.ppt.planner import validate_deck_spec
from labclaw.ppt.renderer import render_deck_to_pptx
from labclaw.ppt.spec import DeckSpec, SlideSpec
from labclaw.ppt.themes import DEFAULT_THEME

EditAction = Literal["update", "insert", "delete", "move", "retheme"]


class RenderOptions(BaseModel):
    """Persisted rendering options so re-renders preserve theme, logo, template, and output path."""

    theme: str = DEFAULT_THEME
    template_path: str | None = None
    logo_path: str | None = None
    output_path: str | None = None


class DeckPackage(BaseModel):
    """Self-contained editable PPT specification + grounded evidence snapshot for multi-turn editing."""

    schema_version: int = 1
    deck: DeckSpec
    bundle: WeeklyEvidenceBundle
    render_options: RenderOptions = Field(default_factory=RenderOptions)


def default_spec_path(pptx_path: Path) -> Path:
    """Return canonical sidecar spec path `<stem>.spec.json` next to `<stem>.pptx`."""
    return pptx_path.with_suffix(".spec.json")


def save_deck_package(
    deck: DeckSpec,
    bundle: WeeklyEvidenceBundle,
    *,
    pptx_path: Path,
    spec_path: Path | None = None,
    theme: str = DEFAULT_THEME,
    template_path: Path | None = None,
    logo_path: Path | None = None,
) -> Path:
    """Persist an editable DeckPackage JSON sidecar next to the rendered .pptx."""
    target = (spec_path or default_spec_path(pptx_path)).resolve()
    pkg = DeckPackage(
        deck=deck,
        bundle=bundle,
        render_options=RenderOptions(
            theme=theme,
            template_path=str(template_path.resolve()) if template_path else None,
            logo_path=str(logo_path.resolve()) if logo_path else None,
            output_path=str(pptx_path.resolve()),
        ),
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(pkg.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(target)
    return target


def load_deck_package(spec_path: Path) -> DeckPackage:
    """Load and validate an editable DeckPackage JSON file."""
    path = spec_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Deck spec file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return DeckPackage.model_validate(raw)


def render_deck_package(
    spec_path: Path,
    *,
    output_path: Path | None = None,
    theme: str | None = None,
    template_path: Path | None = None,
    logo_path: Path | None = None,
    cite_style: Literal["apa7", "gbt7714", "ieee"] | None = None,
    repo: Repository | None = None,
    save_updated_spec: bool = False,
) -> dict[str, Any]:
    """Validate a DeckPackage through Citation/Retraction/Asset/Metric guards and render to .pptx."""
    pkg = load_deck_package(spec_path)
    if cite_style is not None:
        pkg.bundle = pkg.bundle.model_copy(update={"cite_style": cite_style})

    validated_deck, warnings = validate_deck_spec(pkg.deck, pkg.bundle, repo=repo)
    chosen_theme = theme or pkg.render_options.theme or DEFAULT_THEME
    chosen_template = (
        template_path
        if template_path is not None
        else (Path(pkg.render_options.template_path) if pkg.render_options.template_path else None)
    )
    chosen_logo = (
        logo_path
        if logo_path is not None
        else (Path(pkg.render_options.logo_path) if pkg.render_options.logo_path else None)
    )
    chosen_out = (
        output_path.resolve()
        if output_path is not None
        else (
            Path(pkg.render_options.output_path)
            if pkg.render_options.output_path
            else spec_path.resolve().with_name(
                spec_path.name.removesuffix(".spec.json") + ".pptx"
                if spec_path.name.endswith(".spec.json")
                else spec_path.stem + ".pptx"
            )
        )
    )

    render_deck_to_pptx(
        validated_deck,
        pkg.bundle,
        repo,
        chosen_out,
        template_path=chosen_template,
        theme=chosen_theme,
        logo_path=chosen_logo,
    )

    if save_updated_spec:
        save_deck_package(
            validated_deck,
            pkg.bundle,
            pptx_path=chosen_out,
            spec_path=spec_path,
            theme=chosen_theme,
            template_path=chosen_template,
            logo_path=chosen_logo,
        )

    return {
        "ok": True,
        "pptx_path": str(chosen_out),
        "spec_path": str(spec_path.resolve()),
        "slide_count": len(validated_deck.slides),
        "theme": chosen_theme,
        "cite_style": pkg.bundle.cite_style,
        "warnings": warnings,
        "slides": [
            {"index": i, "layout": s.layout, "title": s.title, "section": s.section}
            for i, s in enumerate(validated_deck.slides, start=1)
        ],
    }


def apply_slide_edit(
    spec_path: Path,
    *,
    action: EditAction,
    slide_index: int | None = None,
    target_index: int | None = None,
    updates: dict[str, Any] | None = None,
    deck_updates: dict[str, Any] | None = None,
    theme: str | None = None,
    logo_path: Path | None = None,
    template_path: Path | None = None,
    cite_style: Literal["apa7", "gbt7714", "ieee"] | None = None,
    output_path: Path | None = None,
    repo: Repository | None = None,
) -> dict[str, Any]:
    """Surgically update, insert, delete, move, or retheme slides in a DeckPackage and re-render cleanly."""
    pkg = load_deck_package(spec_path)
    slides = list(pkg.deck.slides)

    if deck_updates:
        allowed_deck_fields = {"title", "subtitle", "author", "lab_name", "date_range", "lang"}
        clean_deck_updates = {k: v for k, v in deck_updates.items() if k in allowed_deck_fields}
        if clean_deck_updates:
            pkg.deck = DeckSpec.model_validate({**pkg.deck.model_dump(mode="json"), **clean_deck_updates})
            slides = list(pkg.deck.slides)

    if action == "update":
        if slide_index is None or not (1 <= slide_index <= len(slides)):
            raise ValueError(f"slide_index must be between 1 and {len(slides)} for action='update'.")
        if not updates:
            raise ValueError("updates dict is required for action='update'.")
        current = slides[slide_index - 1].model_dump(mode="json")
        merged = {**current, **updates}
        slides[slide_index - 1] = SlideSpec.model_validate(merged)

    elif action == "insert":
        if not updates:
            raise ValueError("updates dict with slide fields (at least layout & title) is required for action='insert'.")
        new_slide = SlideSpec.model_validate(updates)
        if slide_index is None:
            # Default: insert right before closing slide if one exists, else append
            pos = len(slides) - 1 if (slides and slides[-1].layout == "closing") else len(slides)
        else:
            pos = max(0, min(len(slides), slide_index - 1))
        slides.insert(pos, new_slide)

    elif action == "delete":
        if slide_index is None or not (1 <= slide_index <= len(slides)):
            raise ValueError(f"slide_index must be between 1 and {len(slides)} for action='delete'.")
        if len(slides) <= 1:
            raise ValueError("Cannot delete the last remaining slide in the deck.")
        slides.pop(slide_index - 1)

    elif action == "move":
        if slide_index is None or not (1 <= slide_index <= len(slides)):
            raise ValueError(f"slide_index must be between 1 and {len(slides)} for action='move'.")
        if target_index is None or not (1 <= target_index <= len(slides)):
            raise ValueError(f"target_index must be between 1 and {len(slides)} for action='move'.")
        item = slides.pop(slide_index - 1)
        slides.insert(target_index - 1, item)

    elif action == "retheme":
        pass  # Deck-level theme / logo / cite_style / deck_updates only

    else:
        raise ValueError(f"Unsupported edit action: {action}")

    pkg.deck = pkg.deck.model_copy(update={"slides": slides})
    if cite_style is not None:
        pkg.bundle = pkg.bundle.model_copy(update={"cite_style": cite_style})

    validated_deck, warnings = validate_deck_spec(pkg.deck, pkg.bundle, repo=repo)
    chosen_theme = theme or pkg.render_options.theme or DEFAULT_THEME
    chosen_template = (
        template_path
        if template_path is not None
        else (Path(pkg.render_options.template_path) if pkg.render_options.template_path else None)
    )
    chosen_logo = (
        logo_path
        if logo_path is not None
        else (Path(pkg.render_options.logo_path) if pkg.render_options.logo_path else None)
    )
    chosen_out = (
        output_path.resolve()
        if output_path is not None
        else (
            Path(pkg.render_options.output_path)
            if pkg.render_options.output_path
            else spec_path.resolve().with_suffix(".pptx")
        )
    )

    # Persist updated & validated spec first, then re-render deterministically
    saved_spec = save_deck_package(
        validated_deck,
        pkg.bundle,
        pptx_path=chosen_out,
        spec_path=spec_path,
        theme=chosen_theme,
        template_path=chosen_template,
        logo_path=chosen_logo,
    )
    render_deck_to_pptx(
        validated_deck,
        pkg.bundle,
        repo,
        chosen_out,
        template_path=chosen_template,
        theme=chosen_theme,
        logo_path=chosen_logo,
    )

    return {
        "ok": True,
        "action": action,
        "pptx_path": str(chosen_out),
        "spec_path": str(saved_spec),
        "slide_count": len(validated_deck.slides),
        "theme": chosen_theme,
        "cite_style": pkg.bundle.cite_style,
        "warnings": warnings,
        "slides": [
            {"index": i, "layout": s.layout, "title": s.title, "section": s.section}
            for i, s in enumerate(validated_deck.slides, start=1)
        ],
    }
