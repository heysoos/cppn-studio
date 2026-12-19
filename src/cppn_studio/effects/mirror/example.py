"""Mirror: a kaleidoscope of six wedges, trained toward a pattern of discs."""

from __future__ import annotations

from ..scene import AddAsset, picture, scene

LABEL = "Mirror"


def _discs(pen, w, h) -> None:
    r = min(w, h)
    for cx, cy, rad, fill in ((0.5, 0.5, 0.36, "white"), (0.5, 0.5, 0.26, "black"), (0.5, 0.5, 0.14, "white"), (0.72, 0.5, 0.06, "black")):
        x, y, q = cx * w, cy * h, rad * r
        pen.ellipse((x - q, y - q, x + q, y + q), fill=fill)


def example(doc, above, add_asset: AddAsset) -> list[dict]:
    png = picture(doc, _discs, "black")
    return scene(
        doc,
        above,
        [
            {
                "op": "add_image",
                "asset": add_asset(png, "mirror-example.png"),
                "name": f"{LABEL} example: target discs",
                "props": {"target": True},
            },
            {
                "op": "add_cppn",
                "name": f"{LABEL} example: pattern",
                "effects": [{"kind": "mirror", "params": {"segments": 6}}],
                "train": {
                    "through_effects": True,
                    "resolution": 128,
                    "objectives": [{"id": "goal-discs", "kind": "image", "source": "layers", "channels": "rgb"}],
                },
            },
        ],
    )
