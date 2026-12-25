"""Marquee selections and fills on rasters.

A selection is a rectangle or an ellipse in document coordinates: {"shape": "rect" | "ellipse",
"box": [x0, y0, x1, y1]}, or a grey picture of how much each pixel is selected, {"shape": "pixels",
"asset": id, "box": the box it fills}. It may have "more": shapes each with "op": "add" | "subtract", taken
in order, and "invert": true to select everything else. Any shape may carry "matrix": [a, b, c, d,
e, f], which places it (x' = a x + c y + e, y' = b x + d y + f): a shape that turned with its layer.
Its coverage of a raster's pixels is antialiased by sampling each pixel 3 x 3 times; a picture is read
once per pixel. Where shapes are soft, adding takes the stronger, max(a, b), and subtracting leaves a (1 - b). A fill is one colour, or a gradient of colour stops laid along a line from one
document point to another (linear) or out from the first (radial).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..assets.sample import raster_frame, sample_image
from ..color import parse_hex_alpha
from ..document.model import Transform
from ..net.coords import from_layer_space, invert_affine, place_affine

SHAPES = ("rect", "ellipse", "pixels")
OPS = ("add", "subtract")
MAX_PARTS = 64
GRADIENTS = ("linear", "radial")
SUB = 3  # samples per pixel along each side
SOFT_CHUNK = 1 << 22  # pixels of a selection with a picture worked out at once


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
    out = {"shape": data["shape"], "box": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]}
    if data["shape"] == "pixels":
        if not isinstance(data.get("asset"), str) or not data["asset"]:
            raise SelectionError("a selection made of pixels needs its picture's asset id")
        if out["box"][0] == out["box"][2] or out["box"][1] == out["box"][3]:
            raise SelectionError("a selection made of pixels needs a box with an area")
        out["asset"] = data["asset"]
    if data.get("matrix") is not None:
        m = data["matrix"]
        if not isinstance(m, (list, tuple)) or len(m) != 6:
            raise SelectionError("a selection's matrix is six numbers [a, b, c, d, e, f]")
        m = [*_point(m[0:2], "a selection's matrix"), *_point(m[2:4], "a selection's matrix"), *_point(m[4:6], "a selection's matrix")]
        if abs(m[0] * m[3] - m[1] * m[2]) < 1e-12:
            raise SelectionError("a selection's matrix must not flatten it")
        out["matrix"] = m
    return out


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


def pictures(selection: dict | None) -> list[str]:
    """The asset ids of the pictures a selection reads."""
    return [p["asset"] for p in [selection, *selection.get("more", ())] if p["shape"] == "pixels"] if selection else []


def placed(selection: dict, scale: float, x: float, y: float) -> dict:
    """The selection with every point p of it moved to scale * p + (x, y), as the art is when the canvas is reframed."""

    def one(part: dict) -> dict:
        if "matrix" in part:
            return {**part, "matrix": _compose([scale, 0.0, 0.0, scale, x, y], part["matrix"])}
        x0, y0, x1, y1 = part["box"]
        return {**part, "box": [scale * x0 + x, scale * y0 + y, scale * x1 + x, scale * y1 + y]}

    out = one(selection)
    if "more" in out:
        out["more"] = [one(part) for part in out["more"]]
    return out


def _inside(part: dict, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if "matrix" in part:  # back into the shape's own space
        a, b, c, d, e, f = part["matrix"]
        det = a * d - b * c
        x, y = x - e, y - f
        x, y = (d * x - c * y) / det, (a * y - b * x) / det
    x0, y0, x1, y1 = part["box"]
    if part["shape"] != "ellipse":  # (a picture fills its box)
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, max((x1 - x0) / 2, 1e-9), max((y1 - y0) / 2, 1e-9)
    u, v = (x - cx) / rx, (y - cy) / ry
    return u * u + v * v <= 1.0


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


def doc_coords(width: int, height: int, aspect: float, transforms: tuple[Transform, ...], sub: int = 1, device="cpu", frame=None) -> torch.Tensor:
    """(height * sub, width * sub, 2): the document point under each (sub-)pixel of a raster that
    sits under `transforms` (outermost first, as a layer's then its mask's), in `frame` (see raster_frame)."""
    fx0, fy0, fx1, fy1 = raster_frame(width, height, aspect, frame)
    xs = fx0 + (torch.arange(width * sub, dtype=torch.float32, device=device) + 0.5) / (width * sub) * (fx1 - fx0)
    ys = fy0 + (torch.arange(height * sub, dtype=torch.float32, device=device) + 0.5) / (height * sub) * (fy1 - fy0)
    xy = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=-1)
    for t in reversed(transforms):
        xy = from_layer_space(xy, t)
    return xy


def _covered(selection: dict, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    inside = _inside(selection, x, y)
    for part in selection.get("more", ()):
        inside = inside | _inside(part, x, y) if part["op"] == "add" else inside & ~_inside(part, x, y)
    return ~inside if selection.get("invert") else inside


def _strength(selection: dict, x: torch.Tensor, y: torch.Tensor, grey) -> torch.Tensor:
    """How much of each point is selected, 0 to 1, by a selection with pictures; `grey(part)` is a picture there."""

    def one(part: dict) -> torch.Tensor:
        inside = _inside(part, x, y).float()
        return inside * grey(part) if part["shape"] == "pixels" else inside

    s = one(selection)
    for part in selection.get("more", ()):
        s = torch.maximum(s, one(part)) if part["op"] == "add" else s * (1.0 - one(part))
    return 1.0 - s if selection.get("invert") else s


def _grey(part: dict, x: torch.Tensor, y: torch.Tensor, pitch: float, assets) -> torch.Tensor:
    """A picture's value at points about `pitch` apart: its alpha if it has one, else its brightness.
    Past its box it goes on as at the edge (the box itself is a shape like any other: see _strength)."""
    if "matrix" in part:
        a, b, c, d, e, f = part["matrix"]
        det = a * d - b * c
        x, y = x - e, y - f
        x, y = (d * x - c * y) / det, (a * y - b * x) / det
        pitch = pitch / math.sqrt(abs(det))
    x0, y0, x1, y1 = part["box"]
    w, h = assets.size(part["asset"])
    hx, hy = (x1 - x0) / w / 2, (y1 - y0) / h / 2  # to the middle of the outermost pixels
    at = torch.stack([x.clamp(x0 + hx, x1 - hx), y.clamp(y0 + hy, y1 - hy)], dim=-1)
    got = sample_image(assets, part["asset"], at, 1.0, pitch, part["box"])
    return got[..., 3] if assets.has_alpha(part["asset"]) else got[..., :3].mean(dim=-1)


def coverage(selection: dict | None, width: int, height: int, aspect: float, transforms: tuple[Transform, ...], device="cpu", frame=None, assets=None) -> np.ndarray:
    """(height, width) float32 in [0, 1]: how much of each pixel is selected; all ones without a selection.
    `assets` (an AssetStore) holds the pictures of a selection made of pixels."""
    if selection is None:
        return np.ones((height, width), np.float32)
    if not all(t == Transform() for t in transforms):
        mapped = _into_raster(selection, transforms)
        if mapped is None:  # a raster squashed flat: sample all of it
            xy = doc_coords(width, height, aspect, transforms, SUB, device, frame)
            held = _strength(selection, xy[..., 0], xy[..., 1], lambda p: _grey(p, xy[..., 0], xy[..., 1], 0.0, assets)) if pictures(selection) else _covered(selection, xy[..., 0], xy[..., 1])
            return held.float().reshape(height, SUB, width, SUB).mean(dim=(1, 3)).cpu().numpy()
        selection = mapped
    # the selection as it lies on the raster: only the pixels it can reach are sampled
    window = _pixel_window(selection, width, height, aspect, frame)
    out = np.zeros((height, width), np.float32)
    if window is not None:
        px0, py0, w, h = window
        out[py0:py0 + h, px0:px0 + w] = _sampled(selection, width, height, aspect, window, device, frame, assets)
    return out


def coverage_in(selection: dict, width: int, height: int, aspect: float, transforms: tuple[Transform, ...], window, device="cpu", frame=None, assets=None) -> np.ndarray:
    """coverage(), only for the pixels in `window` (x0, y0, x1, y1): a stroke reads just the part it
    touches, however large the raster."""
    x0, y0, x1, y1 = window
    if not all(t == Transform() for t in transforms):
        mapped = _into_raster(selection, transforms)
        if mapped is None:
            return coverage(selection, width, height, aspect, transforms, device, frame, assets)[y0:y1, x0:x1]
        selection = mapped
    out = np.zeros((y1 - y0, x1 - x0), np.float32)
    reach = _pixel_window(selection, width, height, aspect, frame)
    if reach is None:
        return out
    px0, py0 = max(x0, reach[0]), max(y0, reach[1])
    px1, py1 = min(x1, reach[0] + reach[2]), min(y1, reach[1] + reach[3])
    if px1 > px0 and py1 > py0:
        out[py0 - y0:py1 - y0, px0 - x0:px1 - x0] = _sampled(selection, width, height, aspect, (px0, py0, px1 - px0, py1 - py0), device, frame, assets)
    return out


def _compose(m: list[float], n: list[float]) -> list[float]:
    """The affine m after n."""
    a, b, c, d, e, f = m
    p, q, r, s, t, u = n
    return [a * p + c * q, b * p + d * q, a * r + c * s, b * r + d * s, a * t + c * u + e, b * t + d * u + f]


def _into_raster(selection: dict, transforms: tuple[Transform, ...]) -> dict | None:
    """The selection in the space of a raster under `transforms` (each shape given the matrix that
    places it there), or None when the raster is squashed flat."""
    placed = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    for t in transforms:  # outermost first
        placed = _compose(placed, place_affine(t))
    a, b, c, d = placed[:4]
    if abs(a * d - b * c) < 1e-12:
        return None
    back = invert_affine(placed)
    one = lambda part: {**part, "matrix": _compose(back, part.get("matrix", [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]))}  # noqa: E731
    out = one(selection)
    if "more" in selection:
        out["more"] = [one(part) for part in selection["more"]]
    return out


def _pixel_window(selection: dict, width: int, height: int, aspect: float, frame=None) -> tuple[int, int, int, int] | None:
    """(px0, py0, w, h): the pixels of a canvas-covering raster the selection can reach (all of them when
    it is inverted), or None when it reaches none."""
    box = bounds(selection)
    if box is None:
        return 0, 0, width, height
    fx0, fy0, fx1, fy1 = raster_frame(width, height, aspect, frame)
    px0 = max(0, math.floor((box[0] - fx0) / (fx1 - fx0) * width) - 1)
    px1 = min(width, math.ceil((box[2] - fx0) / (fx1 - fx0) * width) + 1)
    py0 = max(0, math.floor((box[1] - fy0) / (fy1 - fy0) * height) - 1)
    py1 = min(height, math.ceil((box[3] - fy0) / (fy1 - fy0) * height) + 1)
    return (px0, py0, px1 - px0, py1 - py0) if px1 > px0 and py1 > py0 else None


def _soft(selection: dict, width: int, height: int, aspect: float, window: tuple[int, int, int, int], device, frame, assets) -> np.ndarray:
    """_sampled() of a selection with pictures. Each is read once per pixel, at its centre, so one on the
    raster's own grid comes back exactly; the outlines of the shapes, a picture's box among them, are
    antialiased as ever."""
    px0, py0, w, h = window
    rows = max(1, SOFT_CHUNK // w)
    if h > rows:
        return np.concatenate([_soft(selection, width, height, aspect, (px0, py0 + r, w, min(rows, h - r)), device, frame, assets) for r in range(0, h, rows)])
    fx0, fy0, fx1, fy1 = raster_frame(width, height, aspect, frame)
    sx, sy = (fx1 - fx0) / width, (fy1 - fy0) / height
    # a pixel more on every side, so that an outline between two chunks is seen from both
    cols = torch.arange(px0 - 1, px0 + w + 1, dtype=torch.float32, device=device)
    lines = torch.arange(py0 - 1, py0 + h + 1, dtype=torch.float32, device=device)
    x, y = torch.meshgrid(fx0 + (cols + 0.5) * sx, fy0 + (lines + 0.5) * sy, indexing="xy")
    parts = [selection, *selection.get("more", ())]
    greys = {id(p): _grey(p, x, y, math.sqrt(abs(sx * sy)), assets) for p in parts if p["shape"] == "pixels"}
    out = _strength(selection, x, y, lambda p: greys[id(p)])
    band = torch.zeros(out.shape, dtype=torch.bool, device=out.device)
    for part in parts:
        band |= _borders(_inside(part, x, y))
    r, c = torch.nonzero(band, as_tuple=True)
    if len(r):
        k = (torch.arange(SUB, dtype=torch.float32, device=device) + 0.5) / SUB
        px = fx0 + (cols[c][:, None, None] + k[None, None, :]).expand(-1, SUB, SUB) * sx
        py = fy0 + (lines[r][:, None, None] + k[None, :, None]).expand(-1, SUB, SUB) * sy
        out[r, c] = _strength(selection, px, py, lambda p: greys[id(p)][r, c][:, None, None]).mean(dim=(1, 2))
    return out[1:-1, 1:-1].cpu().numpy()


def _borders(held: torch.Tensor) -> torch.Tensor:
    """The pixels with a neighbour (beside, below or diagonal) on the other side."""
    band = torch.zeros_like(held)
    for a, b in (((slice(None), slice(1, None)), (slice(None), slice(None, -1))), ((slice(1, None), slice(None)), (slice(None, -1), slice(None))), ((slice(1, None), slice(1, None)), (slice(None, -1), slice(None, -1))), ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None)))):
        differs = held[a] != held[b]
        band[a] |= differs
        band[b] |= differs
    return band


def _sampled(selection: dict, width: int, height: int, aspect: float, window: tuple[int, int, int, int], device="cpu", frame=None, assets=None) -> np.ndarray:
    """The coverage of the pixels in `window`, at the points doc_coords() samples. Each pixel's centre
    says in or out; only pixels along the outline (where a neighbour's centre says otherwise) are
    sampled SUB x SUB times."""
    if pictures(selection):
        return _soft(selection, width, height, aspect, window, device, frame, assets)
    px0, py0, w, h = window
    fx0, fy0, fx1, fy1 = raster_frame(width, height, aspect, frame)
    to_x = lambda i: fx0 + (i + 0.5) / (width * SUB) * (fx1 - fx0)  # noqa: E731  (i counts sub-pixels)
    to_y = lambda i: fy0 + (i + 0.5) / (height * SUB) * (fy1 - fy0)  # noqa: E731
    centre = SUB // 2
    cols = torch.arange(px0, px0 + w, dtype=torch.float32, device=device) * SUB + centre
    rows = torch.arange(py0, py0 + h, dtype=torch.float32, device=device) * SUB + centre
    x, y = torch.meshgrid(to_x(cols), to_y(rows), indexing="xy")
    held = _covered(selection, x, y)
    inside = held.float()
    r, c = torch.nonzero(_borders(held), as_tuple=True)
    if len(r):
        k = torch.arange(SUB, dtype=torch.float32, device=device)
        sx = to_x((c.float() + px0)[:, None, None] * SUB + k[None, None, :]).expand(-1, SUB, SUB)
        sy = to_y((r.float() + py0)[:, None, None] * SUB + k[None, :, None]).expand(-1, SUB, SUB)
        inside[r, c] = _covered(selection, sx, sy).float().mean(dim=(1, 2))
    return inside.cpu().numpy()


def bounds(selection: dict) -> tuple[float, float, float, float] | None:
    """The document box [x0, y0, x1, y1] the selection lies in, or None when it is inverted (it
    then reaches everywhere)."""
    if selection.get("invert"):
        return None
    xs, ys = [], []
    for part in [selection] + [p for p in selection.get("more", ()) if p["op"] == "add"]:
        x0, y0, x1, y1 = part["box"]
        a, b, c, d, e, f = part.get("matrix", (1, 0, 0, 1, 0, 0))
        for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            xs.append(a * x + c * y + e)
            ys.append(b * x + d * y + f)
    return min(xs), min(ys), max(xs), max(ys)


def window_coverage(selection: dict, width: int, height: int, aspect: float, window: tuple[int, int, int, int], device="cpu", assets=None) -> np.ndarray:
    """coverage() of a raster covering the canvas (no transforms), for only the pixels in `window`
    (px0, py0, w, h): a big canvas need not be sampled everywhere."""
    return _sampled(selection, width, height, aspect, window, device, assets=assets)


def fill_colours(fill: dict, width: int, height: int, aspect: float, transforms: tuple[Transform, ...], device="cpu", frame=None) -> np.ndarray:
    """(height, width, 4) float32 straight-alpha colour of a fill at each pixel.
    `fill` is {"colour": (r, g, b, a)} or {"gradient": parse_gradient(...)}."""
    if "gradient" not in fill:
        return np.broadcast_to(np.asarray(fill["colour"], np.float32), (height, width, 4))
    g = fill["gradient"]
    xy = doc_coords(width, height, aspect, transforms, 1, device, frame)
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
    """A copy of an (H, W, 4) uint8 raster with the fill laid over it where `cover` (H, W) says.
    Only the box around what the fill covers is worked on, in torch (for its threads)."""
    out = rgba.copy()
    rows, cols = np.flatnonzero(cover.any(axis=1)), np.flatnonzero(cover.any(axis=0))
    if not len(rows) or opacity <= 0:
        return out
    part = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    window = torch.from_numpy(out)[part]  # (out is changed through it)
    a = torch.from_numpy(np.ascontiguousarray(cover[part], np.float32))[..., None] * opacity
    one = colours.strides[0] == 0 and colours.strides[1] == 0  # one colour: no need to spell it out per pixel
    fill = torch.from_numpy(np.array(colours[0, 0], np.float32)) if one else torch.from_numpy(np.ascontiguousarray(colours[part], np.float32))
    a = a * fill[..., 3:4]
    now = window.float() / 255.0
    rgb, alpha = now[..., :3], now[..., 3:4]
    new_alpha = a + alpha * (1 - a)
    rgb = (fill[..., :3] * a + rgb * alpha * (1 - a)) / new_alpha.clamp(min=1e-6)
    window.copy_((torch.cat([rgb, new_alpha], dim=-1).clamp(0, 1) * 255.0).round().to(torch.uint8))
    return out


def fill_grey(grey: np.ndarray, colours: np.ndarray, cover: np.ndarray, opacity: float) -> np.ndarray:
    """A copy of an (H, W) uint8 mask moved toward the fill's brightness (white shows) where `cover` says."""
    part = grey.astype(np.float32) / 255.0
    value = colours[..., :3].mean(axis=-1)
    a = cover * opacity * colours[..., 3]
    return np.round((part + (value - part) * a).clip(0, 1) * 255.0).astype(np.uint8)


def clear_rgba(rgba: np.ndarray, cover: np.ndarray) -> np.ndarray:
    out = rgba.copy()
    rows, cols = np.flatnonzero(cover.any(axis=1)), np.flatnonzero(cover.any(axis=0))
    if not len(rows):
        return out
    part = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))  # only where something is cleared
    out[part + (3,)] = np.round(out[part + (3,)].astype(np.float32) * (1 - cover[part])).astype(np.uint8)
    return out


def clear_grey(grey: np.ndarray, cover: np.ndarray) -> np.ndarray:
    return np.round(grey.astype(np.float32) * (1 - cover)).astype(np.uint8)
