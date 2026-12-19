"""Content-addressed store for imported images (layers, masks, image inputs, targets)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageOps

_ALPHA_MODES = ("LA", "RGBA", "PA", "La", "RGBa")
_SIXTEEN_BIT_MODES = ("I", "I;16", "I;16B", "I;16L", "I;16N")


def _to_rgba(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """(H, W) or (H, W, C) uint8/uint16 -> (H, W, 4), had_alpha."""
    if arr.ndim == 2:
        arr = arr[..., None]
    channels = arr.shape[2]
    full = np.iinfo(arr.dtype).max
    if channels == 1:
        rgb, alpha = np.repeat(arr, 3, axis=2), None
    elif channels == 2:
        rgb, alpha = np.repeat(arr[..., :1], 3, axis=2), arr[..., 1:2]
    elif channels == 3:
        rgb, alpha = arr, None
    else:
        rgb, alpha = arr[..., :3], arr[..., 3:4]
    if alpha is None:
        alpha_arr = np.full(arr.shape[:2] + (1,), full, arr.dtype)
    else:
        alpha_arr = alpha
    return np.ascontiguousarray(np.concatenate([rgb, alpha_arr], axis=2)), alpha is not None


def _as_uint(arr: np.ndarray) -> np.ndarray:
    if arr.dtype in (np.uint8, np.uint16):
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        return np.rint(np.clip(arr, 0.0, 1.0) * 65535).astype(np.uint16)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scaled = (arr.astype(np.float64) - info.min) / (info.max - info.min)
        return np.rint(scaled * 65535).astype(np.uint16)
    raise ValueError(f"unsupported pixel type {arr.dtype}")


def _orient(arr: np.ndarray, orientation: int) -> np.ndarray:
    """Apply a TIFF/EXIF Orientation tag (1-8) so the array is the right way up."""
    if orientation == 2:
        return arr[:, ::-1]
    if orientation == 3:
        return arr[::-1, ::-1]
    if orientation == 4:
        return arr[::-1]
    if orientation == 5:
        return arr.transpose(1, 0, 2)
    if orientation == 6:
        return np.rot90(arr, k=-1)
    if orientation == 7:
        return np.rot90(arr, k=2).transpose(1, 0, 2)
    if orientation == 8:
        return np.rot90(arr, k=1)
    return arr


def _decode_tiff(path: Path) -> tuple[np.ndarray, bool] | None:
    """Read a TIFF with tifffile, keeping 16-bit data. None means "let Pillow try"."""
    try:
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            photometric = page.photometric.name
            if photometric not in ("MINISBLACK", "MINISWHITE", "RGB"):
                return None
            arr = page.asarray()
            associated = any(int(e) == 1 for e in page.extrasamples)
            tag = page.tags.get(274)
            orientation = int(tag.value) if tag is not None else 1
        if arr.ndim not in (2, 3) or (arr.ndim == 3 and not 1 <= arr.shape[2] <= 4):
            return None
        if arr.dtype == bool:  # 1-bit images
            arr = arr.astype(np.uint8) * 255
        arr = _as_uint(arr)
        if photometric == "MINISWHITE":
            arr = np.iinfo(arr.dtype).max - arr
        rgba, had_alpha = _to_rgba(arr)
    except Exception:
        return None
    if had_alpha and associated:
        # "Associated" alpha means the colours were saved premultiplied; the engine works in straight alpha.
        full = float(np.iinfo(rgba.dtype).max)
        alpha = rgba[..., 3:4].astype(np.float64)
        straight = np.where(alpha > 0, rgba[..., :3].astype(np.float64) * full / np.maximum(alpha, 1.0), 0.0)
        rgba[..., :3] = np.rint(np.clip(straight, 0.0, full)).astype(rgba.dtype)
    return np.ascontiguousarray(_orient(rgba, orientation)), had_alpha


def decode_image(path: Path) -> tuple[np.ndarray, bool]:
    """Decode any supported image file to (H, W, 4) RGBA, uint8 or uint16, plus whether it had alpha.

    TIFFs are read with tifffile so 16-bit data survives; everything else goes through Pillow.
    """
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        decoded = _decode_tiff(path)
        if decoded is not None:
            return decoded
    with Image.open(path) as opened:
        img = ImageOps.exif_transpose(opened)
        if img.mode in _SIXTEEN_BIT_MODES:
            # Pillow reports 16-bit greyscale as "I;16" (uint16) or "I" (int32 holding 0..65535).
            return _to_rgba(np.clip(np.asarray(img), 0, 65535).astype(np.uint16))
        had_alpha = img.mode in _ALPHA_MODES or "transparency" in img.info
        return _to_rgba(np.asarray(img.convert("RGBA" if had_alpha else "RGB")))[0], had_alpha


def _halve(arr: np.ndarray) -> np.ndarray:
    """Box-filter down by 2 (alpha-weighted so transparent pixels do not bleed colour).

    Works in strips of rows so a print-size image never needs a full floating-point copy.
    """
    h, w = arr.shape[:2]
    if h == 1 and w == 1:
        return arr
    fy, fx = (2 if h > 1 else 1), (2 if w > 1 else 1)
    oh, ow = (h + fy - 1) // fy, (w + fx - 1) // fx
    full = np.float32(np.iinfo(arr.dtype).max)
    out = np.empty((oh, ow, 4), arr.dtype)
    rows = 64
    for o0 in range(0, oh, rows):
        o1 = min(oh, o0 + rows)
        strip = arr[o0 * fy : o1 * fy]
        pad_h, pad_w = (o1 - o0) * fy - strip.shape[0], ow * fx - w
        if pad_h or pad_w:
            strip = np.pad(strip, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        # the pixels of each block, as one slice per position in the block: adding slices is many
        # times faster than averaging over the block axes of a reshaped array
        parts = [strip[i::fy, j::fx].astype(np.float32) for i in range(fy) for j in range(fx)]
        alpha_sum = sum(part[..., 3] for part in parts)
        plain = sum(part[..., :3] for part in parts) / len(parts)
        if float(alpha_sum.min()) >= full * len(parts):  # opaque, as every painted mask is: a plain average
            rgb = plain
        else:
            weighted = sum(part[..., :3] * part[..., 3:4] for part in parts)
            rgb = np.where(alpha_sum[..., None] > 0, weighted / np.maximum(alpha_sum[..., None], 1e-12), plain)
        out[o0:o1, :, :3] = np.rint(rgb)
        out[o0:o1, :, 3] = np.rint(alpha_sum / len(parts))
    return out


class AssetStore:
    """A folder of files named <id>.<ext>, where id is the first 16 hex chars of the content's sha256."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._paths: dict[str, Path] = {p.stem: p for p in sorted(self.root.iterdir()) if p.is_file()}
        self._images: dict[tuple[str, int], np.ndarray] = {}
        self._alpha: dict[str, bool] = {}
        self._mean_grey: dict[str, float] = {}
        self._content: dict[str, tuple | None] = {}

    def add_bytes(self, data: bytes, ext: str) -> str:
        asset_id = hashlib.sha256(data).hexdigest()[:16]
        if asset_id not in self._paths:
            ext = ext.lower() if ext.startswith(".") else "." + ext.lower()
            path = self.root / f"{asset_id}{ext}"
            path.write_bytes(data)
            self._paths[asset_id] = path
        return asset_id

    def add_array(self, arr: np.ndarray) -> str:
        """Store an (H, W) grey or (H, W, 4) RGBA uint8 raster the app made (a painted mask or layer)."""
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG", compress_level=1)
        asset_id = self.add_bytes(buf.getvalue(), ".png")
        self._images[(asset_id, 0)], self._alpha[asset_id] = _to_rgba(arr)  # no need to decode what was just made
        return asset_id

    def add_file(self, path: Path) -> str:
        path = Path(path)
        return self.add_bytes(path.read_bytes(), path.suffix)

    def path(self, asset_id: str) -> Path:
        return self._paths[asset_id]

    def remove(self, asset_id: str) -> None:
        path = self._paths.pop(asset_id, None)
        if path is not None:
            path.unlink(missing_ok=True)
        self._alpha.pop(asset_id, None)
        self._mean_grey.pop(asset_id, None)
        self._content.pop(asset_id, None)
        for key in [k for k in self._images if k[0] == asset_id]:
            del self._images[key]

    def ids(self) -> list[str]:
        return sorted(self._paths)

    def image(self, asset_id: str, level: int = 0) -> np.ndarray:
        """RGBA array; level n is level 0 box-filtered down by 2**n (stops at 1 pixel)."""
        key = (asset_id, level)
        if key not in self._images:
            if level == 0:
                arr, had_alpha = decode_image(self.path(asset_id))
                self._alpha[asset_id] = had_alpha
                self._images[key] = arr
            else:
                self._images[key] = _halve(self.image(asset_id, level - 1))
        return self._images[key]

    def size(self, asset_id: str) -> tuple[int, int]:
        h, w = self.image(asset_id).shape[:2]
        return w, h

    def has_alpha(self, asset_id: str) -> bool:
        self.image(asset_id)
        return self._alpha[asset_id]

    def content_box(self, asset_id: str) -> tuple[float, float, float, float] | None:
        """(u0, v0, u1, v1), 0 to 1 across and down: the box around the pixels that are not fully
        transparent. The whole image when it has no transparency; None when nothing shows."""
        if asset_id not in self._content:
            alpha = self.image(asset_id)[..., 3]
            h, w = alpha.shape
            rows, cols = np.flatnonzero(alpha.any(axis=1)), np.flatnonzero(alpha.any(axis=0))
            self._content[asset_id] = (
                None if not len(rows) else (cols[0] / w, rows[0] / h, (cols[-1] + 1) / w, (rows[-1] + 1) / h)
            )
        box = self._content[asset_id]
        return None if box is None else tuple(float(v) for v in box)

    def mean_grey(self, asset_id: str) -> float:
        if asset_id not in self._mean_grey:
            arr = self.image(asset_id)
            self._mean_grey[asset_id] = float(arr[..., :3].mean() / np.iinfo(arr.dtype).max)
        return self._mean_grey[asset_id]
