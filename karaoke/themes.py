"""Named colour themes for the rendered video, chosen per song.

A song's theme name lives in ``theme.txt`` in its folder (written by the web UI).
``for_song`` returns the config with that theme's colours swapped in; with no
file, or the "default" theme, the colours in config.toml are used unchanged.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional

from karaoke.config import Config

DEFAULT = "default"
COLOR_KEYS = ("background", "base_color", "fill_color", "past_color", "upcoming_color",
              "progress_fill_color", "progress_outline_color",
              "wait_fill_color", "wait_outro_color")

# Every theme sets every COLOR_KEYS entry. base_color is the line being sung,
# fill_color the sweep across it, past/upcoming the dimmer lines around it.
THEMES: Dict[str, dict] = {
    "sunset": {"label": "Sunset", "colors": {
        "background": "#1A0F1F", "base_color": "#FFF4E6", "fill_color": "#FF8A3D",
        "past_color": "#9C4F2E", "upcoming_color": "#6B5466",
        "progress_fill_color": "#FF8A3D", "progress_outline_color": "#9C4F2E",
        "wait_fill_color": "#FFD166", "wait_outro_color": "#EF476F"}},
    "neon": {"label": "Neon", "colors": {
        "background": "#0D0221", "base_color": "#F8F8FF", "fill_color": "#FF2BD6",
        "past_color": "#8A1F7A", "upcoming_color": "#4D4470",
        "progress_fill_color": "#2DE2E6", "progress_outline_color": "#8A1F7A",
        "wait_fill_color": "#2DE2E6", "wait_outro_color": "#FF2BD6"}},
    "forest": {"label": "Forest", "colors": {
        "background": "#0F1A14", "base_color": "#EEF5E9", "fill_color": "#7BD389",
        "past_color": "#3F7A4F", "upcoming_color": "#4F5F55",
        "progress_fill_color": "#E9C46A", "progress_outline_color": "#3F7A4F",
        "wait_fill_color": "#E9C46A", "wait_outro_color": "#F4A261"}},
    "gold": {"label": "Gold", "colors": {
        "background": "#111111", "base_color": "#FFFFFF", "fill_color": "#FFC83D",
        "past_color": "#8A6D1F", "upcoming_color": "#555555",
        "progress_fill_color": "#FFC83D", "progress_outline_color": "#8A6D1F",
        "wait_fill_color": "#FFC83D", "wait_outro_color": "#E76F51"}},
    "ocean": {"label": "Ocean", "colors": {
        "background": "#061A2B", "base_color": "#E8F4FF", "fill_color": "#4CC9F0",
        "past_color": "#2B6A8F", "upcoming_color": "#3E5568",
        "progress_fill_color": "#F72585", "progress_outline_color": "#2B6A8F",
        "wait_fill_color": "#FFD166", "wait_outro_color": "#F78C6B"}},
    "ruby": {"label": "Ruby", "colors": {
        "background": "#1B0A0C", "base_color": "#FDECEF", "fill_color": "#FF4D6D",
        "past_color": "#8C2F3F", "upcoming_color": "#5C4448",
        "progress_fill_color": "#FF4D6D", "progress_outline_color": "#8C2F3F",
        "wait_fill_color": "#FFB703", "wait_outro_color": "#FB8500"}},
    "paper": {"label": "Paper (light)", "colors": {
        "background": "#F5F1E8", "base_color": "#1D1D1D", "fill_color": "#D62828",
        "past_color": "#A26363", "upcoming_color": "#A8A193",
        "progress_fill_color": "#D62828", "progress_outline_color": "#A26363",
        "wait_fill_color": "#E09F3E", "wait_outro_color": "#D62828"}},
}


def is_known(name: str) -> bool:
    return name == DEFAULT or name in THEMES


def apply(cfg: Config, name: Optional[str]) -> Config:
    """``cfg`` with the named theme's colours; unchanged for default/unknown."""
    theme = THEMES.get(name or DEFAULT)
    if theme is None:
        return cfg
    return replace(cfg, render=replace(cfg.render, **theme["colors"]))


def read(sp) -> str:
    """The song's chosen theme name, or "default"."""
    try:
        name = sp.theme_txt.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return DEFAULT
    return name if is_known(name) else DEFAULT


def write(sp, name: str) -> None:
    if not is_known(name):
        raise ValueError(f"unknown theme {name!r}")
    if name == DEFAULT:
        sp.theme_txt.unlink(missing_ok=True)
    else:
        sp.theme_txt.write_text(name + "\n", encoding="utf-8")


def for_song(sp, cfg: Config) -> Config:
    return apply(cfg, read(sp))


def catalogue(cfg: Config) -> list:
    """Every theme with its resolved colours (default = config.toml's), for the UI."""
    out = [{"name": DEFAULT, "label": "Default",
            "colors": {k: getattr(cfg.render, k) for k in COLOR_KEYS}}]
    out += [{"name": n, "label": t["label"], "colors": dict(t["colors"])}
            for n, t in THEMES.items()]
    return out
