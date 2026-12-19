"""Marquee selections and fills on rasters.

A selection is a rectangle or an ellipse in document coordinates: {"shape": "rect" | "ellipse",
"box": [x0, y0, x1, y1]}, optionally with "more": shapes each with "op": "add" | "subtract", taken
in order, and "invert": true to select everything else. Its coverage of a raster's pixels is antialiased by sampling each pixel
3 x 3 times. A fill is one colour, or a gradient of colour stops laid along a line from one
document point to another (linear) or out from the first (radial).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..assets.sample import image_extent
from ..color import parse_hex_alpha
from ..document.model import Transform
from ..net.coords import inverse, to_layer_space

SHAPES = ("rect", "ellipse")
OPS = ("add", "subtract")
MAX_PARTS = 64
GRADIENTS = ("linear", "radial")
SUB = 3  # samples per pixel along each side


class SelectionError(ValueError):
    pass


def _point(p, what: str) -> tuple[float, float]:
    try:
        if any(isinstance(v, (bool, str)) for v in p[:2]):
            raise TypeError
        x, y = float(p[0]), float(p[1])
    except (TypeError, ValueError, IndexError):
        raise SelectionError(f"{what} must be a point [x, y]") from None
    if not (math.isfinite(x) and math.isfinite(y)):
        raise SelectionError(f"{what} must be finite")
    return x, y


def _shape(data) -> dict:
    if not isinstance(data, dict) or data.get("shape") not in SHAPES:
        raise SelectionError(f"a selection's shape must be one of {SHAPES}")
    box = data.get("box")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise SelectionError("a selection's box must be [x0, y0, x1, y1]")
    (x0, y0), (x1, y1) = _point(box[:2], "a selection's corner"), _point(box[2:], "a selection's corner")
    return {"shape": data["shape"], "box": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]}


def parse_selection(data) -> dict | None:
    """A checked selection, or None for none. Raises SelectionError."""
    if data is None:
        return None
    out = _shape(data)
    more = data.get("more")
    if more is not None:
        if not isinstance(more, (list, tuple)) or len(more) > MAX_PARTS:
            raise SelectionError(f"a selection's 'more' is a list of up to {MAX_PARTS} shapes")
        parts = []
        for part in more:
            if not isinstance(part, dict) or part.get("op") not in OPS:
                raise SelectionError(f"each further shape needs an op, one of {OPS}")
            parts.append({**_shape(part), "op": part["op"]})
        if parts:
            out["more"] = parts
    invert = data.get("invert", False)
    if not isinstance(invert, bool):
        raise SelectionError("a selection's 'invert' is true or false")
    if invert:
        out["invert"] = True
    return out


def _inside(part: dict, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x0, y0, x1, y1 = part["box"]
    if part["shape"] == "rect":
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, max((x1 - x0) / 2, 1e-9), max((y1 - y0) / 2, 1e-9)
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0


def parse_gradient(data) -> dict:
    if not isinstance(data, dict) or data.get("kind") not in GRADIENTS:
        raise SelectionError(f"a gradient's kind must be one of {GRADIENTS}")
    start, end = _point(data.get("from"), "a gradient's start"), _point(data.get("to"), "a gradient's end")
    stops = data.get("stops")
    if not isinstance(stops, (list, tuple)) or not 2 <= len(stops) <= 16:
        raise SelectionError("a gradient needs 2 to 16 stops")
    parsed = []
    for stop in stops:
        try:
            pos, colour = float(stop[0]), parse_hex_alpha(stop[1])
        except (TypeError, ValueError, IndexError):
            raise SelectionError("a gradient stop is [position 0 to 1, colour]") from None
        if not 0.0 <= pos <= 1.0:
            raise SelectionError("a gradient stop's position is from 0 to 1")
        parsed.append((pos, colour))
    parsed.sort(key=lambda s: s[0])
    return {"kind": data["kind"], "from": start, "to": end, "stops": parsed}


def doc_coords(width: int, height: int, aspect: float, transforms: tuple[Transform, ...], sub: int = 1, device="cpu") -> torch.Tensor:
    """(height * sub, width * sub, 2): the document point under each (sub-)pixel of a raster that
    sits under `transforms` (outermost first, as a layer's then its mask's)."""
    hx, hy = image_extent(width, height, aspect)
    xs = (torch.arange(width * sub, dtype=torch.float32, device=device) + 0.5) / (width * sub) * 2 * hx - hx
    ys = (torch.arange(height * sub, dtype=torch.float32, device=device) + 0.5) / (height * sub) * 2 * hy - hy
    xy = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=-1)
    for t in reversed(transforms):
        xy = to_layer_space(xy, inverse(t))
    return xy


def coverage(selection: dict | None, width: int, height: int, aspect: float, transforms: tuple[Transform, ...], device="cpu") -> np.ndarray:
    """(height, width) float32 in [0, 1]: how much of each pixel is selected; all ones without a selection."""
    if selection is None:
        return np.ones((height, width), np.float32)
    xy = doc_coords(width, height, aspect, transforms, SUB, device)
    x, y = xy[..., 0], xy[..., 1]
    inside = _inside(selection, x, y)
    for part in selection.get("more", ()):
        inside = inside | _inside(part, x, y) if part["op"] == "add" else inside & ~_inside(part, x, y)
    if selection.get("invert"):
        inside = ~inside
    cov = inside.float().reshape(height, SUB, width, SUB).mean(dim=(1, 3))
    return cov.cpu().numpy()


def bounds(selection: dict) -> tuple[float, float, float, float] | None:
    """The document box [x0, y0, x1, y1] the selection lies in, or None when it is inverted (it
    then reaches everywhere)."""
    if selection.get("invert"):
        return None
    boxes = [selection["box"]] + [p["box"] for p in selection.get("more", ()) if p["op"] == "add"]
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def window_coverage(selection: dict, width: int, height: int, aspect: float, window: tuple[int, int, int, int], device="cpu") -> np.ndarray:
    """coverage() of a raster covering the canvas (no transforms), for only the pixels in `window`
    (px0, py0, w, h): a big canvas need not be sampled everywhere."""
    px0, py0, w, h = window
    hx, hy = image_extent(width, height, aspect)
    xs = (torch.arange(w * SUB, dtype=torch.float32, device=device) + 0.5) / SUB + px0
    ys = (torch.arange(h * SUB, dtype=torch.float32, device=device) + 0.5) / SUB + py0
    x, y = torch.meshgrid(xs / width * 2 * hx - hx, ys / height * 2 * hy - hy, indexing="xy")
    inside = _inside(selection, x, y)
    for part in selection.get("more", ()):
        inside = inside | _inside(part, x, y) if part["op"] == "add" else inside & ~_inside(part, x, y)
    if selection.get("invert"):
        inside = ~inside
    return inside.float().reshape(h, SUB, w, SUB).mean(dim=(1, 3)).cpu().numpy()


def fill_colours(fill: dict, width: int, height: int, aspect: float, transforms: tuple[Transform, ...], device="cpu") -> np.ndarray:
    """(height, width, 4) float32 straight-alpha colour of a fill at each pixel.
    `fill` is {"colour": (r, g, b, a)} or {"gradient": parse_gradient(...)}."""
    if "gradient" not in fill:
        return np.broadcast_to(np.asarray(fill["colour"], np.float32), (height, width, 4))
    g = fill["gradient"]
    xy = doc_coords(width, height, aspect, transforms, 1, device)
    (ax, ay), (bx, by) = g["from"], g["to"]
    dx, dy = bx - ax, by - ay
    length2 = max(dx * dx + dy * dy, 1e-12)
    if g["kind"] == "linear":
        t = ((xy[..., 0] - ax) * dx + (xy[..., 1] - ay) * dy) / length2
    else:
        t = torch.sqrt((xy[..., 0] - ax) ** 2 + (xy[..., 1] - ay) ** 2) / math.sqrt(length2)
    t = t.clamp(0, 1).cpu().numpy()
    positions = np.asarray([p for p, _ in g["stops"]], np.float32)
    colours = np.asarray([c for _, c in g["stops"]], np.float32)
    return np.stack([np.interp(t, positions, colours[:, k]) for k in range(4)], axis=-1).astype(np.float32)


def fill_rgba(rgba: np.ndarray, colours: np.ndarray, cover: np.ndarray, opacity: float) -> np.ndarray:
    """A copy of an (H, W, 4) uint8 raster with the fill laid over it where `cover` (H, W) says."""
    part = rgba.astype(np.float32) / 255.0
    a = (cover * opacity)[..., None] * colours[..., 3:4]
    rgb, alpha = part[..., :3], part[..., 3:4]
    new_alpha = a + alpha * (1 - a)
    rgb = (colours[..., :3] * a + rgb * alpha * (1 - a)) / np.maximum(new_alpha, 1e-6)
    return np.round(np.concatenate([rgb, new_alpha], axis=-1).clip(0, 1) * 255.0).astype(np.uint8)


def fill_grey(grey: np.ndarray, colours: np.ndarray, cover: np.ndarray, opacity: float) -> np.ndarray:
    """A copy of an (H, W) uint8 mask moved toward the fill's brightness (white shows) where `cover` says."""
    part = grey.astype(np.float32) / 255.0
    value = colours[..., :3].mean(axis=-1)
    a = cover * opacity * colours[..., 3]
    return np.round((part + (value - part) * a).clip(0, 1) * 255.0).astype(np.uint8)


def clear_rgba(rgba: np.ndarray, cover: np.ndarray) -> np.ndarray:
    out = rgba.copy()
    out[..., 3] = np.round(out[..., 3].astype(np.float32) * (1 - cover)).astype(np.uint8)
    return out


def clear_grey(grey: np.ndarray, cover: np.ndarray) -> np.ndarray:
    return np.round(grey.astype(np.float32) * (1 - cover)).astype(np.uint8)
