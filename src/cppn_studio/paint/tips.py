"""Brush tips: a stroke is dabs of a tip stamped along its polyline.

A tip has a shape (round, chalk, spatter), a hardness (how much of the radius is solid), an angle
in degrees and a roundness (the dab is an ellipse, `roundness` as wide across as along `angle`),
a spacing (between dabs, a fraction of the diameter) and a scatter (how far, as a fraction of the
diameter, each dab may land off the line).

Dabs build up as Photoshop's do: each moves the stroke's coverage toward its own by `flow`, so a
stroke never goes past its tip, and `opacity` (applied by the caller) caps the whole stroke. With
flow 1 the brightest dab wins and a stroke does not build up where it crosses itself.

The UI's preview (frontend/src/render/tips.ts) stamps exactly the same dabs: the same placement,
the same random numbers (a 32-bit hash both sides compute alike) and the same falloff. Everything
random is measured in units of the radius from the stroke's first point, so a stroke looks the same
at the screen's scale and at the raster's.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

SHAPES = ("round", "chalk", "spatter")
MIN_STEP = 0.25  # pixels: dabs are never closer than this, however small the brush
SPATTER_DROPS = 5
CHALK_CELLS = 4.0  # grain cells per radius
_M = 0xFFFFFFFF


@dataclass(frozen=True)
class Tip:
    shape: str = "round"
    hardness: float = 1.0
    angle: float = 0.0
    roundness: float = 1.0
    spacing: float = 0.04
    scatter: float = 0.0


# Round tips are spaced closely enough that their strokes are the old line brush's within a pixel,
# even at the largest size.
PRESETS: dict[str, dict] = {
    "hard": {"tip": Tip(hardness=1.0), "flow": 1.0},
    "soft": {"tip": Tip(hardness=0.0), "flow": 1.0},
    "airbrush": {"tip": Tip(hardness=0.0, spacing=0.05), "flow": 0.08},
    "flat": {"tip": Tip(hardness=0.8, roundness=0.3, spacing=0.04), "flow": 1.0},
    "calligraphy": {"tip": Tip(hardness=1.0, angle=45.0, roundness=0.15, spacing=0.03), "flow": 1.0},
    "chalk": {"tip": Tip(shape="chalk", hardness=0.6, spacing=0.06), "flow": 1.0},
    "spatter": {"tip": Tip(shape="spatter", hardness=0.9, spacing=0.6, scatter=0.4), "flow": 1.0},
}


def tip_to_json(tip: Tip) -> dict:
    return asdict(tip)


def tip_from_json(data: dict) -> Tip:
    """A tip from a command's `tip` field; missing fields take the hard round tip's values."""
    if not isinstance(data, dict):
        raise ValueError("a tip is an object")
    base = Tip()
    shape = data.get("shape", base.shape)
    if shape not in SHAPES:
        raise ValueError(f"a tip's shape is one of {', '.join(SHAPES)}")
    try:
        values = {k: float(data.get(k, getattr(base, k))) for k in ("hardness", "angle", "roundness", "spacing", "scatter")}
    except (TypeError, ValueError):
        raise ValueError("a tip's fields are numbers") from None
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("a tip's fields are finite numbers")
    if not 0 <= values["hardness"] <= 1:
        raise ValueError("hardness is from 0 to 1")
    if not 0.05 <= values["roundness"] <= 1:
        raise ValueError("roundness is from 0.05 to 1")
    if not 0.01 <= values["spacing"] <= 5:
        raise ValueError("spacing is from 0.01 to 5 (fractions of the brush's diameter)")
    if not 0 <= values["scatter"] <= 4:
        raise ValueError("scatter is from 0 to 4 (fractions of the brush's diameter)")
    return Tip(shape=shape, **values)


# --- random numbers both sides compute alike -----------------------------------------------------


def hash32(a: int, b: int, c: int) -> int:
    h = (a * 0x9E3779B1 + b * 0x85EBCA77 + c * 0xC2B2AE3D) & _M
    h ^= h >> 16
    h = (h * 0x7FEB352D) & _M
    h ^= h >> 15
    h = (h * 0x846CA68B) & _M
    h ^= h >> 16
    return h


def rand(seed: int, i: int, k: int) -> float:
    """A number in [0, 1) for dab `i`, draw `k` of a stroke."""
    return hash32(seed & _M, i & _M, k & _M) / 4294967296.0


# --- where the dabs go ----------------------------------------------------------------------------


def dab_centres(points, radius: float, tip: Tip, seed: int = 0) -> list[tuple[float, float]]:
    """Dab centres along the polyline: one at its start, one every step, and one at its end."""
    pts = [(float(x), float(y)) for x, y in points]
    step = max(tip.spacing * 2 * radius, MIN_STEP)
    out = [pts[0]]
    travelled = 0.0  # since the last dab
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        length = math.hypot(bx - ax, by - ay)
        if length <= 0:
            continue
        at = step - travelled
        while at <= length:
            out.append((ax + (bx - ax) * at / length, ay + (by - ay) * at / length))
            at += step
        travelled = length - (at - step)
    if travelled > 1e-9:
        out.append(pts[-1])
    if tip.scatter > 0:
        reach = tip.scatter * 2 * radius
        moved = []
        for i, (x, y) in enumerate(out):
            turn, far = 2 * math.pi * rand(seed, i, 0), reach * math.sqrt(rand(seed, i, 1))
            moved.append((x + far * math.cos(turn), y + far * math.sin(turn)))
        out = moved
    return out


def reach(radius: float, tip: Tip) -> float:
    """How far from the line a stroke can touch, in pixels."""
    return radius * (1 + 2 * tip.scatter) + 2


def stroke_window(height: int, width: int, points, radius: float, tip: Tip) -> tuple[int, int, int, int] | None:
    xs, ys = [float(p[0]) for p in points], [float(p[1]) for p in points]
    pad = reach(radius, tip)
    x0, y0 = max(0, math.floor(min(xs) - pad)), max(0, math.floor(min(ys) - pad))
    x1, y1 = min(width, math.ceil(max(xs) + pad)), min(height, math.ceil(max(ys) + pad))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


# --- one dab --------------------------------------------------------------------------------------


def _falloff(d: torch.Tensor, radius: float, hardness: float, pixel: torch.Tensor | None = None, rho: float = 1.0) -> torch.Tensor:
    """Coverage at distance `d` from a dab's centre: the old line brush's profile.

    For an ellipse `d` is measured in units of its long radius; `pixel` is then the distance to the
    edge in pixels, for a hard edge one pixel wide all round.
    """
    soft = radius * (1 - hardness)
    if soft * rho <= 1.0:  # a falloff under a pixel wide, across the narrow way
        return ((radius - d if pixel is None else pixel) + 0.5).clamp(0, 1)
    c = ((radius - d) / soft).clamp(0, 1)
    return c * c * (3 - 2 * c)


def _value_noise(x: torch.Tensor, y: torch.Tensor, seed: int) -> torch.Tensor:
    """Smooth noise in [0, 1], one random value per integer lattice point."""
    ix, iy = torch.floor(x), torch.floor(y)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    ix, iy = ix.to(torch.int64), iy.to(torch.int64)

    def corner(dx: int, dy: int) -> torch.Tensor:
        a = ((ix + dx) & _M) * 0x9E3779B1 + ((iy + dy) & _M) * 0x85EBCA77 + (seed & _M) * 0xC2B2AE3D
        h = a & _M
        h = h ^ (h >> 16)
        h = (h * 0x7FEB352D) & _M
        h = h ^ (h >> 15)
        h = (h * 0x846CA68B) & _M
        h = h ^ (h >> 16)
        return h.to(x.dtype) / 4294967296.0

    top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * fx
    bottom = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * fx
    return top + (bottom - top) * fy


def chalk_grain(x: torch.Tensor, y: torch.Tensor, origin, radius: float, seed: int) -> torch.Tensor:
    """The chalk tip's grain at pixel centres (x, y): fixed to the stroke, so dabs do not fill it in."""
    gx, gy = (x - origin[0]) / radius * CHALK_CELLS, (y - origin[1]) / radius * CHALK_CELLS
    n = 0.65 * _value_noise(gx, gy, seed) + 0.35 * _value_noise(gx * 2.7 + 17.0, gy * 2.7 + 5.0, seed + 1)
    return ((n - 0.3) * 3.0).clamp(0, 1)


def dab_coverage(dx: torch.Tensor, dy: torch.Tensor, radius: float, tip: Tip, index: int, seed: int) -> torch.Tensor:
    """Coverage of dab `index` at offsets (dx, dy) in pixels from its centre (chalk's grain not included)."""
    if tip.shape == "spatter":
        out = torch.zeros_like(dx)
        for k in range(SPATTER_DROPS):
            turn, far = 2 * math.pi * rand(seed, index, 10 + 3 * k), 0.8 * radius * math.sqrt(rand(seed, index, 11 + 3 * k))
            size = radius * (0.08 + 0.17 * rand(seed, index, 12 + 3 * k))
            d = ((dx - far * math.cos(turn)) ** 2 + (dy - far * math.sin(turn)) ** 2).sqrt()
            out = torch.maximum(out, _falloff(d, size, tip.hardness))
        return out
    turn = math.radians(tip.angle)
    cos, sin = math.cos(turn), math.sin(turn)
    u, v = dx * cos + dy * sin, -dx * sin + dy * cos
    rho = max(tip.roundness, 0.05)
    if rho >= 1:
        return _falloff((u * u + v * v).sqrt(), radius, tip.hardness)
    d = (u * u + (v / rho) ** 2).sqrt()
    # the distance to the edge in pixels, near it: (radius - d) over how fast d grows
    grows = (u * u + v * v / rho**4).sqrt()
    pixel = (radius - d) * torch.where(grows > 1e-9, d / grows.clamp(min=1e-9), torch.ones_like(d))
    return _falloff(d, radius, tip.hardness, pixel, rho)


# --- a whole stroke -------------------------------------------------------------------------------


def stamp_coverage(height: int, width: int, points, radius: float, tip: Tip, flow: float, seed: int = 0, device="cpu", window=None) -> torch.Tensor:
    """(rows, cols) coverage in [0, 1] of a stroke over `window` (x0, y0, x1, y1), all of it by default."""
    x0, y0, x1, y1 = window or (0, 0, width, height)
    flow = min(1.0, max(0.0, float(flow)))
    pad = math.ceil(radius * (1.1 if tip.shape == "spatter" else 1.0)) + 2  # a dab's square half-size
    side = 2 * pad + 1
    # the buffer has a margin a dab wide, so every dab's square fits whole
    cover = torch.zeros((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad), dtype=torch.float32, device=device)
    grid = torch.arange(side, dtype=torch.float32, device=device)
    for i, (cx, cy) in enumerate(dab_centres(points, radius, tip, seed)):
        ix, iy = math.floor(cx) - pad, math.floor(cy) - pad  # the pixel at the square's corner
        bx, by = ix - x0 + pad, iy - y0 + pad  # ... in the buffer
        if bx + side <= 0 or by + side <= 0 or bx >= cover.shape[1] or by >= cover.shape[0]:
            continue
        dx = (grid + ix + 0.5 - cx)[None, :].expand(side, side)
        dy = (grid + iy + 0.5 - cy)[:, None].expand(side, side)
        c = dab_coverage(dx, dy, radius, tip, i, seed)
        # clip the square to the buffer
        sx0, sy0 = max(0, -bx), max(0, -by)
        sx1, sy1 = min(side, cover.shape[1] - bx), min(side, cover.shape[0] - by)
        c = c[sy0:sy1, sx0:sx1]
        part = cover[by + sy0 : by + sy1, bx + sx0 : bx + sx1]
        if flow >= 1:
            part.copy_(torch.maximum(part, c))
        else:
            part += flow * (c - part).clamp(min=0)
    out = cover[pad : pad + y1 - y0, pad : pad + x1 - x0]
    if tip.shape == "chalk":
        ys = torch.arange(y0, y1, dtype=torch.float32, device=device) + 0.5
        xs = torch.arange(x0, x1, dtype=torch.float32, device=device) + 0.5
        py, px = torch.meshgrid(ys, xs, indexing="ij")
        first = (float(points[0][0]), float(points[0][1]))
        out = out * chalk_grain(px, py, first, radius, seed)
    return out.contiguous()
