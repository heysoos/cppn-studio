"""Colour-space maths on tensors, all differentiable almost everywhere: sRGB <-> linear light <->
OKLab (Björn Ottosson's matrices) or Evenlab, and a gamut clip that keeps lightness and hue.
Colours are (..., 3).

Evenlab 0.1 is by @XorDev (meetevenlab.vercel.app): MIT License, Copyright (c) 2026 The Evenlab
authors. Its lightness is CIE L* / 100, so one lightness is one luminance whatever the hue."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import torch

HUE_SCALE = 0.12  # network hue output -> turns: a fresh network's hue spans about one turn
LOOP_SCALE = 0.2  # likewise for a looped gradient: about one to two loops over the picture
CLIP_STEPS = 12  # bisection steps of the gamut clip
OKLAB_AB_RANGE = 0.35  # the a and b outputs (tanh, -1..1) are scaled to about this
EVENLAB_AB_RANGE = 0.5  # likewise; sRGB reaches 0.49, at pure blue

_TO_LMS = ((0.4122214708, 0.5363325363, 0.0514459929), (0.2119034982, 0.6806995451, 0.1073969566), (0.0883024619, 0.2817188376, 0.6299787005))
_LMS_TO_LAB = ((0.2104542553, 0.7936177850, -0.0040720468), (1.9779984951, -2.4285922050, 0.4505937099), (0.0259040371, 0.7827717662, -0.8086757660))
_LAB_TO_LMS = ((1.0, 0.3963377774, 0.2158037573), (1.0, -0.1055613458, -0.0638541728), (1.0, -0.0894841775, -1.2914855480))
_LMS_TO_RGB = ((4.0767416621, -3.3077115913, 0.2309699292), (-1.2684380046, 2.6097574011, -0.3413193965), (-0.0041960863, -0.7034186147, 1.7076147010))

# Evenlab: linear sRGB -> (l, y, s), a curve, then (L + 0.16, a, b) before strong chroma is squeezed
_TO_LYS = ((0.4250511451, 0.5237604429, 0.0511884120), (0.2126390059, 0.7151686788, 0.0721923154), (0.0715536254, 0.2665478040, 0.6618985705))
_LYS_TO_EVEN = ((0.0, 1.16, 0.0), (3.935, -4.5406, 0.6056), (0.2014, 1.6796, -1.881))
_EVEN_TO_LYS = ((1 / 1.16, 0.2500098741, 0.0804922806), (1 / 1.16, 0.0, 0.0), (1 / 1.16, 0.0267687340, -0.5230137452))
_LYS_TO_RGB = ((3.7132950976, -2.7231328360, 0.0098377385), (-1.1086074284, 2.2705141366, -0.1619067083), (0.0450176967, -0.6199598375, 1.5749421408))
_TOE = 6 / 29  # below this the curve is a straight line
_GAIN, _SQUEEZE = 1.3, 1.5


@lru_cache(maxsize=32)
def _matrix(rows, dtype, device) -> torch.Tensor:
    with torch.inference_mode(False):  # kept, so it must also serve training
        return torch.tensor(rows, dtype=dtype, device=device)


def _mat(rows, like: torch.Tensor) -> torch.Tensor:
    return _matrix(rows, like.dtype, like.device)


def srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c <= 0.04045, c / 12.92, ((c.clamp_min(0.04045) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c.clamp_min(0.0031308) ** (1.0 / 2.4) - 0.055)


def linear_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    lms = rgb @ _mat(_TO_LMS, rgb).T
    return torch.sign(lms) * lms.abs().pow(1.0 / 3.0) @ _mat(_LMS_TO_LAB, rgb).T


def oklab_to_linear(lab: torch.Tensor) -> torch.Tensor:
    """Linear sRGB, not clipped: saturated OKLab colours land outside 0..1."""
    lms = (lab @ _mat(_LAB_TO_LMS, lab).T) ** 3
    return lms @ _mat(_LMS_TO_RGB, lab).T


def _lstar_curve(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > _TOE**3, t.clamp_min(_TOE**3) ** (1 / 3), t / (3 * _TOE**2) + 4 / 29)


def _chroma(ab: torch.Tensor) -> torch.Tensor:
    return (ab.square().sum(dim=-1, keepdim=True) + 1e-12).sqrt()  # kept off 0, where the root has no slope


def linear_to_evenlab(rgb: torch.Tensor) -> torch.Tensor:
    lab = _lstar_curve(rgb @ _mat(_TO_LYS, rgb).T) @ _mat(_LYS_TO_EVEN, rgb).T
    ab = lab[..., 1:]
    return torch.cat([lab[..., :1] - 0.16, ab * _GAIN / (1 + _SQUEEZE * _chroma(ab))], dim=-1)


def evenlab_to_linear(lab: torch.Tensor) -> torch.Tensor:
    """Linear sRGB, not clipped."""
    ab = lab[..., 1:]
    ab = ab / (_GAIN - _SQUEEZE * _chroma(ab)).clamp_min(0.1)
    lys = torch.cat([lab[..., :1] + 0.16, ab], dim=-1) @ _mat(_EVEN_TO_LYS, lab).T
    lys = torch.where(lys > _TOE, lys**3, (lys - 4 / 29) * (3 * _TOE**2))
    return lys @ _mat(_LYS_TO_RGB, lab).T


def gamut_clip(lab: torch.Tensor, to_linear: Callable[[torch.Tensor], torch.Tensor] = oklab_to_linear) -> torch.Tensor:
    """OKLab, or the space `to_linear` reads, (..., 3) -> linear sRGB in 0..1. A colour outside the gamut keeps its lightness and
    hue and loses just enough chroma to fit (found by bisection, which carries no gradient: the
    chroma it settles on is treated as a constant), where clamping each channel would turn it."""
    lab = torch.cat([lab[..., :1].clamp(0.0, 1.0), lab[..., 1:]], dim=-1)
    lin = to_linear(lab)
    inside = ((lin >= -1e-5) & (lin <= 1.0 + 1e-5)).all(dim=-1)
    out = torch.nonzero(~inside.reshape(-1)).flatten()  # most colours fit: only the others are searched
    if out.numel() == 0:
        return lin.clamp(0.0, 1.0)
    shape, lin, lab = lin.shape, lin.reshape(-1, 3), lab.reshape(-1, 3)[out]
    with torch.no_grad():
        lo, hi = torch.zeros_like(lab[..., :1]), torch.ones_like(lab[..., :1])
        chroma = lab[..., 1:]
        for _ in range(CLIP_STEPS):
            mid = (lo + hi) / 2
            candidate = to_linear(torch.cat([lab[..., :1], chroma * mid], dim=-1))
            ok = ((candidate >= 0.0) & (candidate <= 1.0)).all(dim=-1, keepdim=True)
            lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
    scaled = to_linear(torch.cat([lab[..., :1], chroma * lo], dim=-1))
    return lin.index_copy(0, out, scaled).reshape(shape).clamp(0.0, 1.0)  # the clamp only trims rounding


def grey_lightness(v: torch.Tensor) -> torch.Tensor:
    """An sRGB grey value (0..1) -> its OKLab lightness, so a lightness output reads as RGB's grey
    would (a mid output is mid grey, not darker). Kept off 0, where the cube root's slope is infinite."""
    return srgb_to_linear(v).clamp_min(1e-6) ** (1 / 3)


def grey_lightness_even(v: torch.Tensor) -> torch.Tensor:
    """The same for Evenlab, whose curve is straight near 0."""
    return 1.16 * _lstar_curve(srgb_to_linear(v)) - 0.16


def oklab_to_srgb(lab: torch.Tensor) -> torch.Tensor:
    """OKLab (..., 3) -> gamma-encoded sRGB in 0..1, out-of-gamut colours clipped by hue."""
    return linear_to_srgb(gamut_clip(lab))


def srgb_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    return linear_to_oklab(srgb_to_linear(rgb))


def evenlab_to_srgb(lab: torch.Tensor) -> torch.Tensor:
    return linear_to_srgb(gamut_clip(lab, evenlab_to_linear))


def srgb_to_evenlab(rgb: torch.Tensor) -> torch.Tensor:
    return linear_to_evenlab(srgb_to_linear(rgb))


# the spaces a gradient's colours can be mixed in, besides plain sRGB: (from sRGB, to sRGB)
MIX_SPACES = {"oklab": (srgb_to_oklab, oklab_to_srgb), "evenlab": (srgb_to_evenlab, evenlab_to_srgb)}
