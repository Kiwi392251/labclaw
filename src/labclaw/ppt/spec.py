"""Controlled Pydantic Slide Spec schemas rendered deterministically by python-pptx."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

SlideLayout = Literal[
    "cover",
    "overview",
    "literature_grid",
    "experiment_figure",
    "metrics_table",
    "failure_retro",
    "next_steps",
    "closing",
]


class KPICard(BaseModel):
    label: str
    value: str

    @field_validator("label", "value", mode="before")
    @classmethod
    def _coerce_str(cls, v: Any) -> str:
        return "" if v is None else str(v)


class SlideSpec(BaseModel):
    """Schema for one slide rendered with strict non-overlapping academic geometry."""

    layout: SlideLayout
    section: str = ""
    title: str
    subtitle: str = ""
    bullets: list[str] = Field(default_factory=list)
    table_headers: list[str] = Field(default_factory=list)
    table_rows: list[list[str]] = Field(default_factory=list)
    artifact_id: str | None = None
    figure_caption: str = ""
    takeaway: str = ""
    paper_ids: list[str] = Field(default_factory=list)
    failure_ids: list[str] = Field(default_factory=list)
    kpis: list[KPICard] = Field(default_factory=list)
    speaker_notes: str = ""

    @field_validator("section", "subtitle", "figure_caption", "takeaway", "speaker_notes", mode="before")
    @classmethod
    def _none_to_empty_str(cls, v: Any) -> str:
        return "" if v is None else str(v)

    @field_validator("bullets", "table_headers", "paper_ids", "failure_ids", mode="before")
    @classmethod
    def _none_to_empty_list(cls, v: Any) -> list[str]:
        if v is None:
            return []
        return [str(item) for item in v]

    @field_validator("table_rows", mode="before")
    @classmethod
    def _coerce_table_rows(cls, v: Any) -> list[list[str]]:
        if v is None:
            return []
        return [["" if c is None else str(c) for c in row] for row in v]

    @field_validator("kpis", mode="before")
    @classmethod
    def _coerce_kpis(cls, v: Any) -> list[Any]:
        return [] if v is None else list(v)


class DeckSpec(BaseModel):
    """Complete structured specification for a weekly academic group-meeting presentation."""

    title: str
    subtitle: str = ""
    author: str = ""
    lab_name: str = ""
    date_range: str = ""
    lang: Literal["zh", "en"] = "zh"
    slides: list[SlideSpec] = Field(default_factory=list)

    @field_validator("subtitle", "author", "lab_name", "date_range", mode="before")
    @classmethod
    def _none_to_str(cls, v: Any) -> str:
        return "" if v is None else str(v)

    @field_validator("lang", mode="before")
    @classmethod
    def _normalize_lang(cls, v: Any) -> str:
        s = str(v or "zh").strip().lower()
        if s.startswith("en"):
            return "en"
        return "zh"
