"""Threshold: a pattern pushed to black and white, trained toward bold text."""

from __future__ import annotations

from ..scene import AddAsset, big_text, picture, scene

LABEL = "Threshold"


def example(doc, above, add_asset: AddAsset) -> list[dict]:
    png = picture(doc, lambda pen, w, h: big_text(pen, w, h, "THRESH", "white", 6), "black")
    return scene(
        doc,
        above,
        [
            {
                "op": "add_image",
                "asset": add_asset(png, "threshold-example.png"),
                "name": f"{LABEL} example: target text",
                "props": {"target": True},
            },
            {
                "op": "add_cppn",
                "name": f"{LABEL} example: pattern",
                "effects": [{"kind": "threshold", "params": {"level": 0.5}}],
                "train": {
                    "through_effects": True,
                    "resolution": 128,
                    "objectives": [{"id": "goal-text", "kind": "image", "source": "layers", "channels": "rgb"}],
                },
            },
        ],
    )
