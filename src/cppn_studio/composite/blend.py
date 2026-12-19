"""Blend functions B(cb, cs) on sRGB-encoded colours in [0, 1], shape (..., 3).

Formulas are those of the W3C "Compositing and Blending Level 1" specification, section 10,
except add and subtract, which that spec does not define. The WebGL compositor in the UI
implements this same list; keep the two in step.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from ..document.model import BLEND_MODE_NAMES

_EPS = 1e-12


def lum(c: torch.Tensor) -> torch.Tensor:
    return 0.3 * c[..., 0:1] + 0.59 * c[..., 1:2] + 0.11 * c[..., 2:3]


def _sat(c: torch.Tensor) -> torch.Tensor:
    return c.max(dim=-1, keepdim=True).values - c.min(dim=-1, keepdim=True).values


def _clip_color(c: torch.Tensor) -> torch.Tensor:
    l = lum(c)
    n = c.min(dim=-1, keepdim=True).values
    x = c.max(dim=-1, keepdim=True).values
    c = torch.where(n < 0, l + (c - l) * l / (l - n).clamp_min(_EPS), c)
    c = torch.where(x > 1, l + (c - l) * (1 - l) / (x - l).clamp_min(_EPS), c)
    return c.clamp(0.0, 1.0)  # the divisions above can land one float step outside the range


def _set_lum(c: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
    return _clip_color(c + (l - lum(c)))


def _set_sat(c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    mn = c.min(dim=-1, keepdim=True).values
    rng = c.max(dim=-1, keepdim=True).values - mn
    return torch.where(rng > 0, (c - mn) * s / rng.clamp_min(_EPS), torch.zeros_like(c))


def _normal(cb, cs):
    return cs


def _multiply(cb, cs):
    return cb * cs


def _screen(cb, cs):
    return cb + cs - cb * cs


def _hard_light(cb, cs):
    return torch.where(cs <= 0.5, _multiply(cb, 2 * cs), _screen(cb, 2 * cs - 1))


def _overlay(cb, cs):
    return _hard_light(cs, cb)


def _soft_light(cb, cs):
    d = torch.where(cb <= 0.25, ((16 * cb - 12) * cb + 4) * cb, torch.sqrt(cb.clamp_min(0)))
    return torch.where(cs <= 0.5, cb - (1 - 2 * cs) * cb * (1 - cb), cb + (2 * cs - 1) * (d - cb))


def _add(cb, cs):
    return (cb + cs).clamp(max=1.0)


def _subtract(cb, cs):
    return (cb - cs).clamp(min=0.0)


def _difference(cb, cs):
    return (cb - cs).abs()


def _darken(cb, cs):
    return torch.minimum(cb, cs)


def _lighten(cb, cs):
    return torch.maximum(cb, cs)


def _color_dodge(cb, cs):
    dodged = (cb / (1 - cs).clamp_min(_EPS)).clamp(max=1.0)
    return torch.where(cb <= 0, torch.zeros_like(cb), torch.where(cs >= 1, torch.ones_like(cb), dodged))


def _color_burn(cb, cs):
    burned = 1 - ((1 - cb) / cs.clamp_min(_EPS)).clamp(max=1.0)
    return torch.where(cb >= 1, torch.ones_like(cb), torch.where(cs <= 0, torch.zeros_like(cb), burned))


def _hue(cb, cs):
    return _set_lum(_set_sat(cs, _sat(cb)), lum(cb))


def _saturation(cb, cs):
    return _set_lum(_set_sat(cb, _sat(cs)), lum(cb))


def _color(cb, cs):
    return _set_lum(cs, lum(cb))


def _luminosity(cb, cs):
    return _set_lum(cb, lum(cs))


BLEND_FUNCS: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "normal": _normal,
    "multiply": _multiply,
    "screen": _screen,
    "overlay": _overlay,
    "soft_light": _soft_light,
    "hard_light": _hard_light,
    "add": _add,
    "subtract": _subtract,
    "difference": _difference,
    "darken": _darken,
    "lighten": _lighten,
    "color_dodge": _color_dodge,
    "color_burn": _color_burn,
    "hue": _hue,
    "saturation": _saturation,
    "color": _color,
    "luminosity": _luminosity,
}

assert tuple(BLEND_FUNCS) == BLEND_MODE_NAMES
