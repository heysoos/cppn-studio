"""Export settings, size arithmetic and limits."""

from __future__ import annotations

from dataclasses import dataclass

from ..document.model import Canvas

TIFF_LIMIT_BYTES = 4 * 1024**3  # classic TIFF, which is what Photoshop opens
PNG_LIMIT_BYTES = 2 * 1024**3  # PNG is assembled in RAM before writing
FORMATS = ("tiff16", "png8", "bigtiff16")
SUPERSAMPLES = (1, 2, 4)
ASPECT_TOLERANCE = 0.005


class ExportTooLargeError(ValueError):
    pass


class ExportCancelled(Exception):
    pass


@dataclass
class ExportOptions:
    width: int
    height: int
    dpi: float = 300.0
    format: str = "tiff16"  # "tiff16" | "png8" | "bigtiff16"
    supersample: int = 1  # 1 | 2 | 4
    alpha: bool = False
    tile: int = 1024  # largest tile rendered at once, in pixels per side; a multiple of 16


def size_from_print(width_in: float, height_in: float, dpi: float) -> tuple[int, int]:
    return round(width_in * dpi), round(height_in * dpi)


def estimate_bytes(opts: ExportOptions) -> int:
    """Uncompressed size of the pixel data."""
    channels = 4 if opts.alpha else 3
    bytes_per_sample = 1 if opts.format == "png8" else 2
    return opts.width * opts.height * channels * bytes_per_sample


def written_tile(opts: ExportOptions) -> int:
    """Tile edge written to the file: shrunk under supersampling so a rendered tile stays within opts.tile."""
    return max(16, (opts.tile // opts.supersample) // 16 * 16)


def check(opts: ExportOptions, canvas: Canvas) -> None:
    """Raise ValueError (or ExportTooLargeError) before any rendering if the export cannot go ahead."""
    if opts.format not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}, got {opts.format!r}")
    if opts.supersample not in SUPERSAMPLES:
        raise ValueError(f"supersample must be one of {SUPERSAMPLES}, got {opts.supersample!r}")
    if opts.tile <= 0 or opts.tile % 16 != 0:
        raise ValueError(f"tile must be a positive multiple of 16, got {opts.tile!r}")
    if opts.width < 1 or opts.height < 1:
        raise ValueError("export width and height must be at least 1 pixel")
    if opts.dpi <= 0:
        raise ValueError("dpi must be greater than 0")

    canvas_aspect = canvas.width_px / canvas.height_px
    if abs((opts.width / opts.height) / canvas_aspect - 1.0) > ASPECT_TOLERANCE:
        raise ValueError(
            f"export size {opts.width} x {opts.height} does not match the canvas aspect ratio "
            f"({canvas.width_px} x {canvas.height_px})"
        )

    size = estimate_bytes(opts)
    gib = size / 1024**3
    if opts.format == "tiff16" and size > 0.95 * TIFF_LIMIT_BYTES:
        raise ExportTooLargeError(
            f"this export is about {gib:.1f} GB, over the 4 GB limit of a standard TIFF. Use format "
            "bigtiff16 (Photoshop cannot open BigTIFF), png8, or a smaller size."
        )
    if opts.format == "png8" and size > PNG_LIMIT_BYTES:
        raise ExportTooLargeError(
            f"this export is about {gib:.1f} GB, too large to assemble as a PNG. Use format tiff16 or a smaller size."
        )
