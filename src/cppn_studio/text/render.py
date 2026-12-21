"""A text layer's pixels for a region: every glyph drawn by FreeType (through Pillow) at the
resolution being rendered, so type stays sharp at any zoom and in a full-resolution export.

When the layer is not turned and not stretched, glyphs are drawn straight into the output pixels
at their exact (sub-pixel) places. Otherwise they are drawn at twice the output's density in the
text's own frame and sampled four times per output pixel.

The stroke is FreeType's stroker: a band around each outline. Outside: the band at the full width,
under the fill. Centre: half the width each side, over the fill. Inside: the full width, kept only
inside the letters, over the fill.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFont

from ..color import parse_hex_alpha
from ..net.coords import Region
from .fonts import FontIndex, default_index
from .layout import Layout, layout_layer
from .metrics import font_metrics

MIN_GLYPH_PX = 0.5  # glyphs smaller than this are not drawn
MIN_STROKE_PX = 0.02
MAX_TEXELS = 1 << 25  # the most a turned layer's glyph texture may hold
MAX_GLYPH_PX = 2048.0  # the largest em FreeType is asked to draw; larger glyphs are enlarged from it
MAX_DILATE_PX = 256.0  # the widest band grown at full resolution
BOLD_EM = 0.02  # forced bold grows every outline by this much of the em, each side
ITALIC_SLANT = math.tan(math.radians(12.0))  # forced italic: how far the top leans, per unit of height

_fonts: OrderedDict[tuple, ImageFont.FreeTypeFont] = OrderedDict()
_fonts_lock = threading.Lock()


def _font(path: str, index: int, size: float) -> ImageFont.FreeTypeFont:
    key = (path, index, round(size, 4))
    with _fonts_lock:
        font = _fonts.get(key)
        if font is not None:
            _fonts.move_to_end(key)
            return font
    font = ImageFont.truetype(path, size=key[2], index=index, layout_engine=ImageFont.Layout.BASIC)
    with _fonts_lock:
        _fonts[key] = font
        while len(_fonts) > 48:
            _fonts.popitem(last=False)
    return font


def _glyph(font, ch: str, fx: float, fy: float, stroke: float) -> tuple[np.ndarray, int, int]:
    mask, (ox, oy) = font.getmask2(ch, "L", anchor="ls", start=(fx, fy), stroke_width=stroke)
    w, h = mask.size
    if w == 0 or h == 0:
        return np.zeros((0, 0), np.float32), ox, oy
    return np.asarray(Image.Image()._new(mask), dtype=np.float32) / 255.0, ox, oy


def _embolden(font, ch: str, fx: float, fy: float, r: float, a: np.ndarray, ox: int, oy: int) -> tuple[np.ndarray, int, int]:
    """The glyph grown by `r` all round: FreeType's band at that radius joined with the glyph."""
    b, bx, by = _glyph(font, ch, fx, fy, r)
    if b.size == 0 or a.size == 0:
        return a, ox, oy
    out = b.copy()
    _stamp(out, a, ox - bx, oy - by)
    return out, bx, by


def _slant(a: np.ndarray, ox: int, oy: int, fy: float) -> tuple[np.ndarray, int, int]:
    """The glyph leaned right by ITALIC_SLANT about its baseline (at fy, in the glyph's pixels)."""
    h, w = a.shape
    if h == 0 or w == 0:
        return a, ox, oy
    at_top, at_bottom = ITALIC_SLANT * (fy - oy), ITALIC_SLANT * (fy - oy - h)
    left = math.floor(min(at_top, at_bottom, 0.0))
    right = math.ceil(max(at_top, at_bottom, 0.0))
    nw = w + right - left + 1
    img = Image.fromarray(np.ascontiguousarray(a, dtype=np.float32), mode="F")
    out = img.transform((nw, h), Image.Transform.AFFINE, (1.0, ITALIC_SLANT, left - at_top, 0.0, 1.0, 0.0), Image.Resampling.BILINEAR)
    return np.clip(np.asarray(out, dtype=np.float32), 0.0, 1.0), ox + left, oy


def _rule(x0: float, y0: float, x1: float, y1: float, W: int, H: int, margin: float) -> tuple[np.ndarray, int, int]:
    """Coverage of the rectangle (pixel edges at whole numbers), cut to the picture and `margin`."""
    x0, x1 = max(x0, -margin), min(x1, W + margin)
    y0, y1 = max(y0, -margin), min(y1, H + margin)
    if x0 >= x1 or y0 >= y1:
        return np.zeros((0, 0), np.float32), 0, 0
    ix, iy = math.floor(x0), math.floor(y0)
    xs = np.arange(ix, math.ceil(x1))
    ys = np.arange(iy, math.ceil(y1))
    cx = np.clip(np.minimum(xs + 1, x1) - np.maximum(xs, x0), 0.0, 1.0)
    cy = np.clip(np.minimum(ys + 1, y1) - np.maximum(ys, y0), 0.0, 1.0)
    return np.outer(cy, cx).astype(np.float32), ix, iy


def _stamp(acc: np.ndarray, a: np.ndarray, x: int, y: int) -> None:
    """Union `a` into `acc` with its top-left corner at (x, y): each glyph over the last, as a
    canvas draws them one by one."""
    h, w = a.shape
    H, W = acc.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    sub = a[y0 - y : y1 - y, x0 - x : x1 - x]
    dst = acc[y0:y1, x0:x1]
    dst += sub * (1.0 - dst)


def _stamp_scaled(acc: np.ndarray, a: np.ndarray, gx: float, gy: float, k: float) -> None:
    """Union `a`, drawn `k` times larger, into `acc` with its top-left corner at (gx, gy). Only the
    part that lands in `acc` is ever enlarged."""
    if k == 1.0:
        _stamp(acc, a, math.floor(gx), math.floor(gy))
        return
    if a.size == 0:
        return
    # a border of empty pixels, so the enlarged part can start and end on whole pixels of `acc`
    # (Pillow refuses a box that reaches outside the picture) and lose only empty ones
    pad = math.ceil(1.0 / k) + 1
    a = np.pad(a, pad)
    gx, gy = gx - pad * k, gy - pad * k
    h, w = a.shape
    H, W = acc.shape
    x0, y0 = max(0, math.ceil(gx)), max(0, math.ceil(gy))
    x1, y1 = min(W, math.floor(gx + w * k)), min(H, math.floor(gy + h * k))
    if x0 >= x1 or y0 >= y1:
        return
    box = ((x0 - gx) / k, (y0 - gy) / k, (x1 - gx) / k, (y1 - gy) / k)
    big = Image.fromarray(np.ascontiguousarray(a, dtype=np.float32), mode="F").resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR, box=box)
    sub = np.clip(np.asarray(big, dtype=np.float32), 0.0, 1.0)
    dst = acc[y0:y1, x0:x1]
    dst += sub * (1.0 - dst)


def _grow(a: np.ndarray, r: float, pad: int, outside: float) -> np.ndarray:
    """`a`, padded by `pad` with `outside`, grown by a disc of radius `r` (an FFT convolution)."""
    grown = np.pad(a, pad, constant_values=outside)
    k = 2 * pad + 1
    yy, xx = np.mgrid[0:k, 0:k] - pad
    disc = np.clip(r + 0.5 - np.hypot(xx, yy), 0.0, 1.0).astype(np.float32)
    size = (grown.shape[0] + k - 1, grown.shape[1] + k - 1)
    out = torch.fft.irfft2(torch.fft.rfft2(torch.from_numpy(grown), s=size) * torch.fft.rfft2(torch.from_numpy(disc), s=size), s=size)
    return out[pad : pad + grown.shape[0], pad : pad + grown.shape[1]].clamp(0.0, 1.0).numpy().astype(np.float32)


def _ring(ink: np.ndarray, r: float) -> tuple[np.ndarray, int]:
    """The band within `r` of the ink's outline, as FreeType's stroker means it, and the padding
    added on each side: near the ink from outside, and near the outside from within the ink."""
    pad = math.ceil(r) + 1
    return _grow(ink, r, pad, 0.0) * _grow(1.0 - ink, r, pad, 1.0), pad


def _edge(ink: np.ndarray) -> np.ndarray:
    """Ink pixels next to a pixel without ink: where the outline runs."""
    solid = np.pad(ink > 0.5, 1)
    bare = ~solid[:-2, 1:-1] | ~solid[2:, 1:-1] | ~solid[1:-1, :-2] | ~solid[1:-1, 2:]
    return solid[1:-1, 1:-1] & bare


def _band(font, ch: str, fx: float, fy: float, r: float, ink: np.ndarray, ox: int, oy: int, grown: bool = False) -> tuple[np.ndarray, float, float, float]:
    """The stroke band of one glyph at radius `r`: coverage, its top-left (glyph pixels) and its
    pixel size. FreeType's band is used unless it misses the outline it is drawn along, as it does
    once the radius outgrows the letter (the band turns inside out); then it is grown from the ink.
    `grown`: the ink is not the font's outline (emboldened, leaned), so the band is always grown from it."""
    if ink.size == 0:
        return np.zeros((0, 0), np.float32), ox, oy, 1.0
    h, w = ink.shape
    if grown:
        b, bx, by = ink, ox, oy
    else:
        b, bx, by = _glyph(font, ch, fx, fy, r)
    y, x = oy - by, ox - bx
    if not grown and 0 <= y and 0 <= x and y + h <= b.shape[0] and x + w <= b.shape[1]:
        if not (_edge(ink) & (b[y : y + h, x : x + w] < 0.5)).any():
            return b, bx, by, 1.0
    q = max(1.0, r / MAX_DILATE_PX)  # very wide bands are grown at a lower resolution
    if q > 1.0:
        small = Image.fromarray(ink, mode="F").resize((max(1, round(w / q)), max(1, round(h / q))), Image.Resampling.BILINEAR)
        ink = np.asarray(small, dtype=np.float32)
    ring, pad = _ring(ink, r / q)
    return ring, ox - pad * q, oy - pad * q, q


def _draw(lay: Layout, path: str, index: int, size_px: float, to_px, shape: tuple[int, int], stroke_px: float, bold: bool = False, italic: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """Fill and stroke-band coverage of every glyph, drawn at `size_px` (the em in target pixels),
    each glyph's pen placed at to_px(x, y). Glyphs larger than MAX_GLYPH_PX are drawn at that size
    and enlarged where they land, so no size asks FreeType for more than it can draw."""
    fill = np.zeros(shape, np.float32)
    band = np.zeros(shape, np.float32) if stroke_px >= MIN_STROKE_PX else None
    if size_px < MIN_GLYPH_PX:
        return fill, band
    k = max(1.0, size_px / MAX_GLYPH_PX)
    font = _font(path, index, size_px / k)
    H, W = shape
    reach = 2.0 * size_px + stroke_px + 2  # how far a glyph's ink may lie from its pen
    for g in lay.glyphs:
        if g.ch.isspace():
            continue
        X, Y = to_px(g.x, g.y)
        if X < -reach or Y < -reach or X > W + reach or Y > H + reach:
            continue
        # drawn at full size, the pen's fraction of a pixel goes to FreeType; enlarged, it is in the placing
        ix, iy = (math.floor(X), math.floor(Y)) if k == 1.0 else (X, Y)
        fx, fy = X - ix, Y - iy
        a, ox, oy = _glyph(font, g.ch, fx, fy, 0.0)
        if bold and size_px * BOLD_EM >= MIN_STROKE_PX:
            a, ox, oy = _embolden(font, g.ch, fx, fy, size_px * BOLD_EM / k, a, ox, oy)
        if italic:
            a, ox, oy = _slant(a, ox, oy, fy)
        _stamp_scaled(fill, a, ix + ox * k, iy + oy * k, k)
        if band is not None:
            b, bx, by, q = _band(font, g.ch, fx, fy, stroke_px / k, a, ox, oy, grown=bold or italic)
            _stamp_scaled(band, b, ix + bx * k, iy + by * k, k * q)
    for x0, x1, top, bottom in lay.rules:  # underlines
        (X0, Y0), (X1, Y1) = to_px(x0, top), to_px(x1, bottom)
        ink, ix, iy = _rule(min(X0, X1), min(Y0, Y1), max(X0, X1), max(Y0, Y1), W, H, stroke_px + 2)
        if ink.size == 0:
            continue
        _stamp(fill, ink, ix, iy)
        if band is not None:
            ring, pad = _ring(ink, stroke_px)
            _stamp(band, ring, ix - pad, iy - pad)
    return fill, band


def _colour(hex_: str) -> tuple[np.ndarray, float]:
    r, g, b, a = parse_hex_alpha(hex_)
    return np.array([r, g, b], np.float32), float(a)


def _composite(layer, fill: torch.Tensor, band: torch.Tensor | None) -> torch.Tensor:
    cf, af = _colour(layer.color)
    cf_t = torch.tensor(cf, device=fill.device)
    fa = fill * af
    if band is None:
        rgb = cf_t.expand(*fill.shape, 3)
        return torch.cat([rgb, fa.unsqueeze(-1)], dim=-1).contiguous()
    cs, as_ = _colour(layer.stroke_color)
    cs_t = torch.tensor(cs, device=fill.device)
    if layer.stroke_position == "outside":
        sa = (band + fill - band * fill) * as_  # the band and everything inside it, under the fill
        alpha = fa + sa * (1 - fa)
        rgb = cf_t * fa.unsqueeze(-1) + cs_t * (sa * (1 - fa)).unsqueeze(-1)
    else:
        sa = (band * fill if layer.stroke_position == "inside" else band) * as_  # over the fill
        alpha = sa + fa * (1 - sa)
        rgb = cs_t * sa.unsqueeze(-1) + cf_t * (fa * (1 - sa)).unsqueeze(-1)
    there = alpha > 1e-6
    rgb = torch.where(there.unsqueeze(-1), rgb / alpha.clamp_min(1e-6).unsqueeze(-1), cf_t.expand_as(rgb))
    return torch.cat([rgb, alpha.unsqueeze(-1)], dim=-1).contiguous()


def stroke_radius(layer, px_per_text_px: float) -> float:
    w = layer.stroke_width * px_per_text_px
    return w / 2 if layer.stroke_position == "center" else w


def render_text(layer, canvas, region: Region, device, index: FontIndex | None = None) -> torch.Tensor:
    """(H, W, 4) straight-alpha float32 in [0, 1]."""
    shape = (region.height, region.width)
    face, _ = (index or default_index()).resolve(layer.font, layer.style)
    if face is None or not layer.text or layer.stroke_width < 0:
        return torch.zeros(*shape, 4, device=device)
    lay = layout_layer(layer, font_metrics(face), canvas.dpi)
    t = layer.transform
    unit = canvas.height_px / 2.0  # text pixels in one layer unit
    dx = (region.x1 - region.x0) / region.width
    dy = (region.y1 - region.y0) / region.height
    c, s = math.cos(t.rotation), math.sin(t.rotation)
    ax, ay = t.scale_x / unit, t.scale_y / unit
    # text pixels -> output pixel coordinates (pixel edges at whole numbers)
    m = np.array([[ax * c / dx, -ay * s / dx, (t.tx - region.x0) / dx], [ax * s / dy, ay * c / dy, (t.ty - region.y0) / dy]])
    f = t.scale / unit / dx  # output pixels per text pixel (the mean of the two axes when stretched)
    straight = abs(s) < 1e-9 and c > 0 and t.scale_x == t.scale_y > 0 and abs(dx - dy) <= 1e-9 * abs(dx) and layer.hscale == layer.vscale

    if straight:
        fill, band = _draw(
            lay, face.path, face.index, lay.size * layer.vscale * f,
            lambda x, y: (m[0, 0] * x + m[0, 2], m[1, 1] * y + m[1, 2]), shape, stroke_radius(layer, f), layer.bold, layer.italic,
        )
        fill_t = torch.from_numpy(fill).to(device)
        band_t = torch.from_numpy(band).to(device) if band is not None else None
        return _composite(layer, fill_t, band_t)

    # turned or stretched: draw in the text's own frame, then sample it
    inv = np.linalg.inv(np.vstack([m, [0, 0, 1]]))[:2]
    corners = np.array([[0, 0, 1], [region.width, 0, 1], [0, region.height, 1], [region.width, region.height, 1]], float)
    seen = corners @ inv.T
    reach = lay.size * max(layer.hscale, layer.vscale) + layer.stroke_width
    bx0, by0, bx1, by1 = lay.bounds
    bx0, by0 = max(bx0 - reach, seen[:, 0].min()), max(by0 - reach, seen[:, 1].min())
    bx1, by1 = min(bx1 + reach, seen[:, 0].max()), min(by1 + reach, seen[:, 1].max())
    if bx0 >= bx1 or by0 >= by1:
        return torch.zeros(*shape, 4, device=device)
    density = 2.0 * max(abs(t.scale_x), abs(t.scale_y)) / unit / dx * max(1.0, layer.hscale / layer.vscale)  # texels per text pixel, down: enough for the more stretched axis
    fyt = density
    fxt = density * layer.vscale / layer.hscale
    texels = (bx1 - bx0) * fxt * (by1 - by0) * fyt
    if texels > MAX_TEXELS:
        shrink = math.sqrt(MAX_TEXELS / texels)
        fxt, fyt = fxt * shrink, fyt * shrink
    # the texels on one lattice from the text's origin, whatever part of it this region sees: the
    # tiles of an export then draw exactly what one render of the whole canvas does
    bx0, by0 = math.floor(bx0 * fxt) / fxt, math.floor(by0 * fyt) / fyt
    bx1, by1 = math.ceil(bx1 * fxt) / fxt, math.ceil(by1 * fyt) / fyt
    tw, th = max(1, round((bx1 - bx0) * fxt)), max(1, round((by1 - by0) * fyt))
    fill, band = _draw(
        lay, face.path, face.index, lay.size * layer.vscale * fyt,
        lambda x, y: ((x - bx0) * fxt, (y - by0) * fyt), (th, tw), stroke_radius(layer, fyt), layer.bold, layer.italic,
    )
    tex = torch.from_numpy(np.stack([fill, band if band is not None else fill])).to(device).unsqueeze(0)
    # four taps per output pixel, at the centres of its quarters
    sub_x = (torch.arange(region.width * 2, dtype=torch.float64) + 0.5) / 2
    sub_y = (torch.arange(region.height * 2, dtype=torch.float64) + 0.5) / 2
    py, px = torch.meshgrid(sub_y, sub_x, indexing="ij")
    tx = inv[0, 0] * px + inv[0, 1] * py + inv[0, 2]
    ty = inv[1, 0] * px + inv[1, 1] * py + inv[1, 2]
    gx = ((tx - bx0) * fxt / tw) * 2 - 1
    gy = ((ty - by0) * fyt / th) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1).to(device=device, dtype=torch.float32).unsqueeze(0)
    sampled = F.grid_sample(tex, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    sampled = F.avg_pool2d(sampled, 2)[0]
    return _composite(layer, sampled[0], sampled[1] if band is not None else None)
