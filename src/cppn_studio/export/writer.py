"""File writers: tiled 16-bit TIFF streamed tile by tile, and 8-bit PNG."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageCms


@lru_cache(maxsize=1)
def srgb_icc() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def write_tiff(
    path: Path, tiles: Iterator[np.ndarray], width: int, height: int, channels: int, tile: int, dpi: float, big: bool
) -> None:
    """Write a tiled uint16 TIFF from full-size (tile, tile, channels) arrays in row-major order.

    The whole image is never held in memory. Classic TIFF unless `big`.
    """
    extra = {"extrasamples": ("unassalpha",)} if channels == 4 else {}
    with tifffile.TiffWriter(path, bigtiff=big) as tif:
        tif.write(
            tiles,
            shape=(height, width, channels),
            dtype=np.uint16,
            tile=(tile, tile),
            photometric="rgb",
            planarconfig="contig",
            compression="zlib",
            resolution=(dpi, dpi),
            resolutionunit="INCH",
            iccprofile=srgb_icc(),
            metadata=None,
            **extra,
        )


def write_png(path: Path, image: np.ndarray, dpi: float) -> None:
    """Write an (H, W, 3 or 4) uint8 array as PNG with dpi and an sRGB profile."""
    Image.fromarray(image).save(path, format="PNG", dpi=(dpi, dpi), icc_profile=srgb_icc())
