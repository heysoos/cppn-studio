"""Colour to alpha: black text on white, with the white removed so the pattern shows through."""

from __future__ import annotations

from ..scene import AddAsset, big_text, picture, scene

LABEL = "Colour to alpha"


def example(doc, above, add_asset: AddAsset) -> list[dict]:
    png = picture(doc, lambda pen, w, h: big_text(pen, w, h, "ALPHA", "black", 3), "white")
    return scene(
        doc,
        above,
        [
            {"op": "add_cppn", "name": f"{LABEL} example: pattern"},
            {
                "op": "add_image",
                "asset": add_asset(png, "colour-to-alpha-example.png"),
                "name": f"{LABEL} example: black text on white",
                "effects": [{"kind": "colour_to_alpha", "params": {"colour": "#ffffff"}}],
            },
        ],
    )
