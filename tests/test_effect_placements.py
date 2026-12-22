"""The settings each effect gets on a placed layer (moved, turned, stretched, flipped), written down for
the canvas's side to check itself against: frontend/src/gl/effectPlacement.test.ts reads the same file.

After adding an effect or a setting: `python tests/test_effect_placements.py` writes the file again.
"""

import json
from pathlib import Path

import pytest

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, resolve
from cppn_studio.net.coords import Region, local_affine

FIXTURE = Path(__file__).parent / "fixtures" / "effect_placements.json"
REGION = dict(x0=-1.5, y0=-1.0, x1=1.5, y1=1.0, width=96, height=64)
PLACEMENTS = {
    "as it is": {},
    "moved": dict(tx=0.3, ty=-0.1),
    "turned": dict(rotation=0.5),
    "turned more than once round": dict(rotation=7.0),
    "stretched": dict(tx=0.2, rotation=0.5, scale_x=1.4, scale_y=0.7),
    "flipped across": dict(scale_x=-1.0),
    "flipped down": dict(scale_y=-1.0),
    "flipped both ways": dict(scale_x=-1.0, scale_y=-1.0),
    "turned half round": dict(rotation=3.141592653589793),
    "all at once": dict(tx=0.2, ty=0.1, rotation=0.6, scale_x=-1.3, scale_y=0.8),
}
PLACED_UNITS = ("size", "angle", "point")


def _placed(params: tuple) -> list:
    return [p for p in params if p.unit in PLACED_UNITS or p.kind == "point"]


def made() -> dict:
    out = {"region": REGION, "effects": {}, "cases": []}
    for c in registry.catalogue():
        out["effects"][c["kind"]] = {"local": c["local"], "params": [p for p in c["params"] if p["unit"] in PLACED_UNITS or p["kind"] == "point"]}
    for name, t in PLACEMENTS.items():
        t = Transform(**t)
        space = Space(Region(**REGION), t)
        want = {}
        for kind, mod in sorted(registry.effects().items()):
            r = resolve(mod.SPEC, {}, space)
            want[kind] = {k: r[k] for k in [p.name for p in _placed(mod.SPEC.params)] + ["doc_origin"]}
        transform = dict(tx=t.tx, ty=t.ty, rotation=t.rotation, scale_x=t.scale_x, scale_y=t.scale_y)
        out["cases"].append({"name": name, "transform": transform, "toLocal": local_affine(t), "want": want})
    return json.loads(json.dumps(out))


def _near(a, b, at=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), at
        for k in a:
            _near(a[k], b[k], f"{at}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), at
        for i, (x, y) in enumerate(zip(a, b)):
            _near(x, y, f"{at}/{i}")
    elif isinstance(a, float):
        assert a == pytest.approx(b, abs=1e-9), at
    else:
        assert a == b, at


def test_the_written_down_settings_are_the_engines():
    _near(json.loads(FIXTURE.read_text(encoding="utf-8")), made())


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(made(), separators=(",", ":")).replace('{"name"', '\n{"name"') + "\n", encoding="utf-8")
