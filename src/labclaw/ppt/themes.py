"""Authentic academic presentation color themes for 16:9 university group-meeting decks."""

from __future__ import annotations

from dataclasses import dataclass

from pptx.dml.color import RGBColor


@dataclass(frozen=True)
class PPTTheme:
    """High-contrast, projector-friendly academic color palette (pure white canvas + top nav)."""

    name: str
    label_zh: str
    label_en: str
    primary: RGBColor  # Top navigation bar, cover band, table header, takeaway banner
    secondary: RGBColor  # Pill accents, bullet markers, secondary emphasis
    nav_inactive: RGBColor  # Inactive tab labels on primary top nav bar
    banner_sub: RGBColor  # Subtitle text on primary cover band
    canvas: RGBColor  # Slide background (pure white for projector clarity)
    card_bg: RGBColor  # Card surface
    soft_tint: RGBColor  # Zebra rows & subtle observation panel tint
    border: RGBColor  # Hairline structural divider
    nav_shadow: RGBColor  # Crisp hairline beneath top nav bar
    ink: RGBColor  # Primary dark body ink
    slate: RGBColor  # Secondary body/subtitle ink
    muted: RGBColor  # Footnotes & metadata
    danger: RGBColor  # Failure retrospective accent (honest crimson)
    danger_tint: RGBColor  # Soft tint for failure table alternating rows
    white: RGBColor = RGBColor(0xFF, 0xFF, 0xFF)


THEMES: dict[str, PPTTheme] = {
    "academic_blue": PPTTheme(
        name="academic_blue",
        label_zh="经典学术蓝",
        label_en="Classic Academic Blue",
        primary=RGBColor(0x0C, 0x49, 0x94),
        secondary=RGBColor(0x1D, 0x6A, 0xB9),
        nav_inactive=RGBColor(0x9E, 0xC4, 0xEB),
        banner_sub=RGBColor(0xDC, 0xEA, 0xF8),
        canvas=RGBColor(0xFF, 0xFF, 0xFF),
        card_bg=RGBColor(0xFF, 0xFF, 0xFF),
        soft_tint=RGBColor(0xF3, 0xF7, 0xFC),
        border=RGBColor(0xD4, 0xDF, 0xEC),
        nav_shadow=RGBColor(0xC7, 0xD6, 0xE8),
        ink=RGBColor(0x1E, 0x29, 0x3B),
        slate=RGBColor(0x4B, 0x5B, 0x73),
        muted=RGBColor(0x6C, 0x7A, 0x8F),
        danger=RGBColor(0x9B, 0x2C, 0x2C),
        danger_tint=RGBColor(0xFD, 0xF3, 0xF3),
    ),
    "academic_green": PPTTheme(
        name="academic_green",
        label_zh="科研墨绿",
        label_en="Forest Research Green",
        primary=RGBColor(0x0E, 0x5A, 0x3A),
        secondary=RGBColor(0x1E, 0x7D, 0x54),
        nav_inactive=RGBColor(0xA4, 0xD4, 0xBE),
        banner_sub=RGBColor(0xDC, 0xF0, 0xE6),
        canvas=RGBColor(0xFF, 0xFF, 0xFF),
        card_bg=RGBColor(0xFF, 0xFF, 0xFF),
        soft_tint=RGBColor(0xF2, 0xF8, 0xF5),
        border=RGBColor(0xD1, 0xE3, 0xDA),
        nav_shadow=RGBColor(0xC2, 0xDA, 0xCE),
        ink=RGBColor(0x1E, 0x29, 0x3B),
        slate=RGBColor(0x47, 0x5B, 0x53),
        muted=RGBColor(0x6A, 0x7D, 0x75),
        danger=RGBColor(0x9B, 0x2C, 0x2C),
        danger_tint=RGBColor(0xFD, 0xF3, 0xF3),
    ),
    "academic_purple": PPTTheme(
        name="academic_purple",
        label_zh="典雅学术紫",
        label_en="Academic Purple",
        primary=RGBColor(0x5B, 0x21, 0x70),
        secondary=RGBColor(0x7B, 0x3A, 0x94),
        nav_inactive=RGBColor(0xCF, 0xB2, 0xDC),
        banner_sub=RGBColor(0xEB, 0xDC, 0xF2),
        canvas=RGBColor(0xFF, 0xFF, 0xFF),
        card_bg=RGBColor(0xFF, 0xFF, 0xFF),
        soft_tint=RGBColor(0xF8, 0xF4, 0xFA),
        border=RGBColor(0xDF, 0xD3, 0xE6),
        nav_shadow=RGBColor(0xD3, 0xC2, 0xDD),
        ink=RGBColor(0x1E, 0x29, 0x3B),
        slate=RGBColor(0x56, 0x4B, 0x66),
        muted=RGBColor(0x76, 0x6C, 0x85),
        danger=RGBColor(0x9B, 0x2C, 0x2C),
        danger_tint=RGBColor(0xFD, 0xF3, 0xF3),
    ),
    "academic_crimson": PPTTheme(
        name="academic_crimson",
        label_zh="学术绛红",
        label_en="Cardinal Academic Red",
        primary=RGBColor(0x8C, 0x1D, 0x24),
        secondary=RGBColor(0xB0, 0x33, 0x3B),
        nav_inactive=RGBColor(0xE6, 0xB5, 0xB8),
        banner_sub=RGBColor(0xF6, 0xDE, 0xDF),
        canvas=RGBColor(0xFF, 0xFF, 0xFF),
        card_bg=RGBColor(0xFF, 0xFF, 0xFF),
        soft_tint=RGBColor(0xFC, 0xF4, 0xF4),
        border=RGBColor(0xE8, 0xD5, 0xD6),
        nav_shadow=RGBColor(0xDF, 0xC5, 0xC7),
        ink=RGBColor(0x1E, 0x29, 0x3B),
        slate=RGBColor(0x63, 0x4A, 0x4D),
        muted=RGBColor(0x82, 0x6A, 0x6D),
        danger=RGBColor(0x9B, 0x2C, 0x2C),
        danger_tint=RGBColor(0xFD, 0xF0, 0xF0),
    ),
}

DEFAULT_THEME = "academic_blue"
VALID_THEME_NAMES = tuple(THEMES.keys())


def resolve_theme(name: str | None = None) -> PPTTheme:
    """Resolve a theme name (or short alias like 'blue', 'green', 'purple', 'red') to PPTTheme."""
    if not name:
        return THEMES[DEFAULT_THEME]
    key = name.strip().lower().replace("-", "_")
    aliases = {
        "blue": "academic_blue",
        "navy": "academic_blue",
        "green": "academic_green",
        "forest": "academic_green",
        "purple": "academic_purple",
        "violet": "academic_purple",
        "red": "academic_crimson",
        "crimson": "academic_crimson",
    }
    key = aliases.get(key, key)
    return THEMES.get(key, THEMES[DEFAULT_THEME])
