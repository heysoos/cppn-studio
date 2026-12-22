"""Sampling stored images at arbitrary coordinates with bounded GPU memory."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .store import AssetStore


def image_extent(img_w: int, img_h: int, canvas_aspect: float) -> tuple[float, float]:
    """Half extents (hx, hy) of an image centred at the origin, contain-fitted in the canvas."""
    img_aspect = img_w / img_h
    if img_aspect >= canvas_aspect:
        return canvas_aspect, canvas_aspect / img_aspect
    return img_aspect, 1.0


def raster_frame(img_w: int, img_h: int, canvas_aspect: float, frame=None) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1): the box an image covers in its layer's space: `frame` when it has one, else
    the image contain-fitted in the canvas, centred."""
    if frame is not None:
        return float(frame[0]), float(frame[1]), float(frame[2]), float(frame[3])
    hx, hy = image_extent(img_w, img_h, canvas_aspect)
    return -hx, -hy, hx, hy


def sample_image(store: AssetStore, asset_id: str, xy: torch.Tensor, canvas_aspect: float, px_size: float, frame=None, extend: bool = False) -> torch.Tensor:
    """xy (h, w, 2) -> (h, w, 4) float32 RGBA in [0, 1] on xy.device; all zero outside the image, or with
    `extend` what the image holds at the nearest point of its edge.

    px_size is the spacing of the samples in the same units as xy; it selects the mip level, so
    minified images are averaged instead of aliased. Only the window of the image that the
    samples touch is moved to the device.
    """
    img_w, img_h = store.size(asset_id)
    fx0, fy0, fx1, fy1 = raster_frame(img_w, img_h, canvas_aspect, frame)
    out_shape = xy.shape[:-1] + (4,)

    texel = (fy1 - fy0) / img_h
    # The small epsilon keeps the choice stable when the ratio is an exact power of two: each
    # tile computes px_size from its own bounds, and rounding must not flip the level between tiles.
    level = max(0, int(math.floor(math.log2(px_size / texel) + 1e-6))) if px_size > 0 else 0
    level = min(level, int(math.ceil(math.log2(max(img_w, img_h)))) if max(img_w, img_h) > 1 else 0)
    arr = store.image(asset_id, level)
    h, w = arr.shape[:2]

    x, y = xy[..., 0], xy[..., 1]
    if extend:
        x, y = x.clamp(fx0, fx1), y.clamp(fy0, fy1)
    inside = (x >= fx0) & (x <= fx1) & (y >= fy0) & (y <= fy1)
    if not bool(inside.any()):
        return torch.zeros(out_shape, dtype=torch.float32, device=xy.device)

    # continuous pixel coordinates; pixel i spans [i, i + 1). A level's pixel is 2**level pixels of
    # the image (the last one, when the size is odd, reaching past its edge), so the levels stay on
    # one grid, whatever the image's size.
    step_x = 2**level if w > 1 else img_w
    step_y = 2**level if h > 1 else img_h
    u = (x - fx0) / (fx1 - fx0) * img_w / step_x
    v = (y - fy0) / (fy1 - fy0) * img_h / step_y
    u_in, v_in = u[inside], v[inside]
    x0 = max(0, min(w - 1, int(math.floor(float(u_in.min()) - 0.5)) - 1))
    y0 = max(0, min(h - 1, int(math.floor(float(v_in.min()) - 0.5)) - 1))
    x1 = max(x0 + 1, min(w, int(math.ceil(float(u_in.max()) + 0.5)) + 1))
    y1 = max(y0 + 1, min(h, int(math.ceil(float(v_in.max()) + 0.5)) + 1))

    full = float(np.iinfo(arr.dtype).max)
    if arr.dtype == np.uint8:  # moved as bytes, made floats by torch's threads (or the GPU)
        crop = torch.from_numpy(np.ascontiguousarray(arr[y0:y1, x0:x1])).to(xy.device).float() / full
    else:
        crop = torch.from_numpy(arr[y0:y1, x0:x1].astype(np.float32)).to(xy.device) / full
    crop = crop.permute(2, 0, 1).unsqueeze(0)  # (1, 4, ch, cw)
    # Interpolate premultiplied colour, so whatever is stored under transparent pixels cannot bleed into edges.
    crop[:, :3] *= crop[:, 3:4]

    grid = torch.stack([(u - x0) / (x1 - x0) * 2.0 - 1.0, (v - y0) / (y1 - y0) * 2.0 - 1.0], dim=-1)
    grid = grid.reshape(1, -1, 1, 2)
    sampled = F.grid_sample(crop, grid, mode="bilinear", padding_mode="border", align_corners=False)
    sampled = sampled.reshape(4, -1)
    sampled[:3] /= sampled[3:4].clamp_min(1e-8)  # where alpha is 0 the premultiplied colour is 0 too
    sampled *= inside.reshape(1, -1)
    return sampled.T.reshape(out_shape)
