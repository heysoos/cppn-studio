"""Choke: a hard white star over a pattern; the effect pulls its edge in."""

from __future__ import annotations

from ..scene import AddAsset, picture, scene, star

LABEL = "Choke / spread"


def example(doc, above, add_asset: AddAsset) -> list[dict]:
    png = picture(doc, lambda pen, w, h: star(pen, w, h, (255, 255, 255, 255)), (0, 0, 0, 0), mode="RGBA")
    return scene(
        doc,
        above,
        [
            {"op": "add_cppn", "name": f"{LABEL} example: pattern"},
            {
                "op": "add_image",
                "asset": add_asset(png, "choke-example.png"),
                "name": f"{LABEL} example: white star",
                "effects": [{"kind": "choke", "params": {"amount": -0.01}}],
            },
        ],
    )
