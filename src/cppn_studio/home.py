"""Where the app keeps its settings, presets, calibration and logs. Imports nothing heavy."""

from __future__ import annotations

import os
from pathlib import Path


def app_home() -> Path:
    """`$CPPN_STUDIO_HOME`, else `~/.cppn-studio`. Before the rename the app was CPPN Maker: its
    folder (`~/.cppn-maker`) and variable (`$CPPN_MAKER_HOME`) are still used when nothing newer is."""
    override = os.environ.get("CPPN_STUDIO_HOME") or os.environ.get("CPPN_MAKER_HOME")
    if override:
        return Path(override)
    new, old = Path.home() / ".cppn-studio", Path.home() / ".cppn-maker"
    return old if old.is_dir() and not new.exists() else new
