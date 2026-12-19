"""What the examples share: pictures drawn in code and the commands that place a scene."""

from __future__ import annotations

import io
import math
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

from ..document.model import Document, new_id

AddAsset = Callable[[bytes, str], str]  # (png bytes, name) -> asset id


def picture(doc: Document, draw: Callable[[ImageDraw.ImageDraw, int, int], None], background, mode: str = "RGB", long_side: int = 512) -> bytes:
    """A PNG as wide as the canvas's aspect, drawn by `draw(pen, width, height)`."""
    aspect = doc.canvas.width_px / doc.canvas.height_px
    w, h = (long_side, max(1, round(long_side / aspect))) if aspect >= 1 else (max(1, round(long_side * aspect)), long_side)
    img = Image.new(mode, (w, h), background)
    draw(ImageDraw.Draw(img), w, h)
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def big_text(pen: ImageDraw.ImageDraw, w: int, h: int, text: str, fill, bold: int = 0) -> None:
    """The default font scaled so the text spans most of the width, centred."""
    size = 20
    font = ImageFont.load_default(size=size)
    width = pen.textlength(text, font=font)
    size = max(8, int(size * 0.8 * w / max(width, 1)))
    font = ImageFont.load_default(size=size)
    pen.text((w / 2, h / 2), text, font=font, fill=fill, anchor="mm", stroke_width=bold, stroke_fill=fill)


def star(pen: ImageDraw.ImageDraw, w: int, h: int, fill) -> None:
    cx, cy, r = w / 2, h / 2, min(w, h) * 0.42
    pts = [
        (cx + (r if i % 2 == 0 else r * 0.45) * math.sin(i * math.pi / 5), cy - (r if i % 2 == 0 else r * 0.45) * math.cos(i * math.pi / 5))
        for i in range(10)
    ]
    pen.polygon(pts, fill=fill)


def scene(doc: Document, above: str | None, parts: list[dict]) -> list[dict]:
    """Commands that add a scene's layers (bottom first) just above `above`, or on top.

    Each part is {"op": "add_cppn" | "add_image", ..., "name": ..., "props": {...}, "effects": [...],
    "train": {...}}; ids are chosen here so the later commands can name the layers.
    """
    cmds: list[dict] = []
    ids = [new_id() for _ in parts]
    for lid, part in zip(ids, parts):
        add = {"op": part["op"], "id": lid, **{k: v for k, v in part.items() if k in ("asset", "seed", "preset")}}
        cmds.append(add)
        cmds.append({"op": "set_layer", "id": lid, "props": {"name": part["name"], **part.get("props", {})}})
        for fx in part.get("effects", []):
            cmds.append({"op": "add_effect", "id": lid, "kind": fx["kind"], "params": fx.get("params", {})})
        if "train" in part:
            cmds.append({"op": "set_train", "id": lid, "props": part["train"]})
    if above is not None:
        index = next((i for i, l in enumerate(doc.layers) if l.id == above), None)
        if index is not None:
            for n, lid in enumerate(ids):
                cmds.append({"op": "move_layer", "id": lid, "index": index + 1 + n})
    return cmds
