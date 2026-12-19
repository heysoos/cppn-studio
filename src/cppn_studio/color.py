"""Colour string parsing (no torch, so validation can use it)."""

from __future__ import annotations

import re

_HEX = re.compile(r"#[0-9a-fA-F]{6}")


def parse_hex(colour: str) -> tuple[float, float, float]:
    """'#rrggbb' -> (r, g, b) floats in [0, 1]."""
    if not isinstance(colour, str) or not _HEX.fullmatch(colour):
        raise ValueError(f"colour must look like '#rrggbb', got {colour!r}")
    return tuple(int(colour[i : i + 2], 16) / 255.0 for i in (1, 3, 5))


_HEX_ALPHA = re.compile(r"#[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?")


def parse_hex_alpha(colour: str) -> tuple[float, float, float, float]:
    """'#rrggbb' or '#rrggbbaa' -> (r, g, b, a) floats in [0, 1]; without 'aa' the colour is opaque."""
    if not isinstance(colour, str) or not _HEX_ALPHA.fullmatch(colour):
        raise ValueError(f"colour must look like '#rrggbb' or '#rrggbbaa', got {colour!r}")
    return tuple(int(colour[i : i + 2], 16) / 255.0 for i in range(1, len(colour), 2)) + ((1.0,) if len(colour) == 7 else ())
