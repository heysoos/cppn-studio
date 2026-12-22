"""Every command the Session accepts is one undo step: undo puts back exactly what was there
(document, weights, pixels, restore points, training state) and redo puts back exactly the result.

One example per command (some have several variants), each run on a small scene with a CPPN
layer with effects, a second CPPN with a mask, an image, a pixel layer and a text layer.
A command without an example fails `test_every_command_has_an_example`."""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import Session
from cppn_studio.document.serialize import doc_to_json

# Commands that are not undo steps, with the reason. Empty: every command is undoable.
NOT_UNDOABLE: dict[str, str] = {"fold_group": "how the Layers panel shows a group is no edit (tests/test_groups.py)"}

W, H = 64, 48


def _png(size=(8, 8), seed=0):
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray((rng.random((size[1], size[0], 4)) * 255).astype(np.uint8), "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _preset(store, name):
    return next(p for p in store.list() if p["name"] == name)


def _scene(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    ids = {"a": s.doc.layers[0].id}
    s.apply({"op": "set_canvas", "props": {"width_px": W, "height_px": H}})
    s.apply({"op": "set_net", "id": ids["a"], "props": {"widths": [8, 8], "z_dim": 4}})
    ids["img_asset"] = s.import_asset(_png(seed=1), "i.png")["id"]
    ids["mask_asset"] = s.import_asset(_png((6, 6), seed=2), "m.png")["id"]
    ids["b"] = s.apply({"op": "add_cppn", "seed": 7, "id": "b"})
    s.apply({"op": "set_net", "id": "b", "props": {"widths": [6, 6], "z_dim": 3}})
    ids["img"] = s.apply({"op": "add_image", "asset": ids["img_asset"], "id": "img"})
    ids["pt"] = s.apply({"op": "add_pixels", "id": "pt"})
    ids["tx"] = s.apply({"op": "add_text", "props": {"text": "Hi", "size": 20}, "id": "tx"})
    ids["fx1"] = s.apply({"op": "add_effect", "id": ids["a"], "kind": "blur", "params": {"radius": 0.02}})
    ids["fx2"] = s.apply({"op": "add_effect", "id": ids["a"], "kind": "invert"})
    s.apply({"op": "set_mask", "id": "b", "mask": {"asset": ids["mask_asset"], "channel": "luma"}})
    s.new_history()
    return s, ids


def _edit_weights(s, ids):
    s.apply({"op": "set_weights", "id": ids["a"], "layer": 0, "neuron": 0, "input": 0, "value": 1.5})


def _paint_something(s, ids):
    s.apply({"op": "fill", "id": ids["pt"], "on": "layer", "colour": "#ff8800"})


def _copy_a(s, ids):
    s.copy_layers([ids["a"]])


def _trained_mark(s, ids):
    s.ctx.nets.set_mark(s._layer_by_id(ids["a"]), "trained")
    _edit_weights(s, ids)


def _anchor(s, ids):
    s.ctx.nets.set_anchor(s._layer_by_id(ids["a"]))
    _edit_weights(s, ids)


def _preset_loaded(s, ids):
    p = _preset(s.presets, "Acid Moire")
    s.apply({"op": "apply_preset", "id": ids["a"], "name": "Acid Moire", "props": p["net"], "z": p["z"]})
    _edit_weights(s, ids)


def _rated(s, ids):
    s.apply({"op": "set_rate", "id": ids["a"], "column": 1, "scale": 2.0})


def _masked_a(s, ids):
    s.apply({"op": "set_mask", "id": ids["a"], "mask": {"asset": ids["mask_asset"], "channel": "luma"}})


def _masked_paint(s, ids):
    _paint_something(s, ids)
    s.apply({"op": "set_mask", "id": ids["pt"], "mask": {"asset": ids["mask_asset"], "channel": "luma"}})


def _preset_cmd(s, ids):
    p = _preset(s.presets, "Acid Moire")
    return {"op": "apply_preset", "id": ids["a"], "name": "Acid Moire", "props": p["net"], "z": p["z"]}


RECT = {"shape": "rect", "box": [-0.5, -0.4, 0.5, 0.4]}

def _grouped(s, ids):
    """The network and the image in a group with an opacity and a painted mask."""
    _anchor(s, ids)
    s.apply({"op": "group", "ids": [ids["a"], ids["img"]], "id": "g"})
    s.apply({"op": "set_layer", "id": "g", "props": {"opacity": 0.6}})
    s.apply({"op": "paint", "id": "g", "on": "mask", "points": [[0.0, 0.0]], "size": 0.5, "opacity": 1.0, "erase": True})


# (op, label, setup(s, ids) or None, command(ids) -> dict)  (command may take (s, ids) via `needs_session`)
EXAMPLES = [
    ("set_layer", "opacity", None, lambda s, i: {"op": "set_layer", "id": i["a"], "props": {"opacity": 0.4}}),
    ("set_layer", "adjust", None, lambda s, i: {"op": "set_layer", "id": i["b"], "props": {"adjust": {"hue": 40.0}}}),
    ("set_layer", "transform", None, lambda s, i: {"op": "set_layer", "id": i["img"], "props": {"transform": {"tx": 0.2, "rotation": 0.3}}}),
    ("add_effect", "posterize", None, lambda s, i: {"op": "add_effect", "id": i["img"], "kind": "posterize"}),
    ("set_effect", "blur radius", None, lambda s, i: {"op": "set_effect", "id": i["a"], "effect": i["fx1"], "props": {"params": {"radius": 0.05}}}),
    ("move_effect", "to the front", None, lambda s, i: {"op": "move_effect", "id": i["a"], "effect": i["fx2"], "to": 0}),
    ("remove_effect", "invert", None, lambda s, i: {"op": "remove_effect", "id": i["a"], "effect": i["fx2"]}),
    ("set_net", "reshape", None, lambda s, i: {"op": "set_net", "id": i["a"], "props": {"widths": [8, 6, 4]}}),
    ("set_net", "reshape a trained net", _edit_weights, lambda s, i: {"op": "set_net", "id": i["a"], "props": {"widths": [8, 8, 8]}}),
    ("set_net", "activation", None, lambda s, i: {"op": "set_net", "id": i["a"], "props": {"activation": "sine"}}),
    ("apply_preset", "Acid Moire", None, _preset_cmd),
    ("set_train", "lr", None, lambda s, i: {"op": "set_train", "id": i["a"], "props": {"lr": 0.0123}}),
    ("set_rate", "scale", None, lambda s, i: {"op": "set_rate", "id": i["a"], "column": 1, "scale": 3.0}),
    ("set_rate", "freeze a neuron", None, lambda s, i: {"op": "set_rate", "id": i["a"], "column": 1, "neuron": 2, "frozen": True}),
    ("reset_rates", "all", _rated, lambda s, i: {"op": "reset_rates", "id": i["a"]}),
    ("set_weights", "one weight", None, lambda s, i: {"op": "set_weights", "id": i["a"], "layer": 0, "neuron": 1, "input": 0, "value": 2.5}),
    ("set_weights", "a bias", None, lambda s, i: {"op": "set_weights", "id": i["a"], "layer": 1, "neuron": 1, "bias": 0.7}),
    ("scale_weights", "column", None, lambda s, i: {"op": "scale_weights", "id": i["a"], "column": 1, "factor": 2.0}),
    ("scale_weights", "neuron", None, lambda s, i: {"op": "scale_weights", "id": i["a"], "column": 1, "neuron": 0, "factor": -1.0}),
    ("reset_weights", "to seed", _edit_weights, lambda s, i: {"op": "reset_weights", "id": i["a"], "to": "seed"}),
    ("reset_weights", "to zero", None, lambda s, i: {"op": "reset_weights", "id": i["a"], "to": "zero"}),
    ("reset_weights", "to preset", _preset_loaded, lambda s, i: {"op": "reset_weights", "id": i["a"], "to": "preset"}),
    ("reset_weights", "to trained", _trained_mark, lambda s, i: {"op": "reset_weights", "id": i["a"], "to": "trained"}),
    ("reset_weights", "to original", _anchor, lambda s, i: {"op": "reset_weights", "id": i["a"], "to": "original"}),
    ("reset_weights", "one neuron", _edit_weights, lambda s, i: {"op": "reset_weights", "id": i["a"], "to": "zero", "layer": 0, "neuron": 0}),
    ("reseed", "new seed", None, lambda s, i: {"op": "reseed", "id": i["a"], "seed": 99}),
    ("set_z", "latent", None, lambda s, i: {"op": "set_z", "id": i["a"], "z": [0.5, -0.5, 0.25, 1.0]}),
    ("set_mask", "from an image", None, lambda s, i: {"op": "set_mask", "id": i["a"], "mask": {"asset": i["mask_asset"], "channel": "r"}}),
    ("set_mask", "from a layer", None, lambda s, i: {"op": "set_mask", "id": i["a"], "mask": {"layer": i["b"], "channel": "luma"}}),
    ("set_mask", "remove", None, lambda s, i: {"op": "set_mask", "id": i["b"], "mask": None}),
    ("set_mask_props", "invert", None, lambda s, i: {"op": "set_mask_props", "id": i["b"], "props": {"invert": True}}),
    ("set_mask_props", "move", None, lambda s, i: {"op": "set_mask_props", "id": i["b"], "props": {"transform": {"tx": 0.3}}}),
    ("add_pixels", "on top", None, lambda s, i: {"op": "add_pixels"}),
    ("add_pixels", "above a layer", None, lambda s, i: {"op": "add_pixels", "above": i["a"], "id": "pt2"}),
    ("paint", "on a pixel layer", None, lambda s, i: {"op": "paint", "id": i["pt"], "on": "layer", "points": [[-0.5, 0.0], [0.5, 0.1]], "size": 0.3, "colour": "#3366ff"}),
    ("paint", "with a tip", None, lambda s, i: {"op": "paint", "id": i["pt"], "on": "layer", "points": [[-0.3, -0.2], [0.4, 0.2]], "size": 0.2, "colour": "#00ff00", "tip": {"shape": "chalk", "hardness": 0.6, "spacing": 0.1}, "flow": 0.8, "seed": 3}),
    ("paint", "on a mask", None, lambda s, i: {"op": "paint", "id": i["b"], "on": "mask", "points": [[0.0, 0.0], [0.3, 0.2]], "size": 0.4, "erase": True}),
    ("paint", "on a mask that is not there yet", None, lambda s, i: {"op": "paint", "id": i["a"], "on": "mask", "points": [[0.0, 0.0], [0.3, 0.2]], "size": 0.4, "erase": True}),
    ("fill", "colour on pixels", None, lambda s, i: {"op": "fill", "id": i["pt"], "on": "layer", "colour": "#ff0000"}),
    ("fill", "gradient in a selection", None, lambda s, i: {"op": "fill", "id": i["pt"], "on": "layer", "selection": RECT, "gradient": {"kind": "linear", "from": [-1, 0], "to": [1, 0], "stops": [[0, "#000000"], [1, "#ffffff"]]}}),
    ("fill", "a gradient of three stops", None, lambda s, i: {"op": "fill", "id": i["pt"], "on": "layer", "gradient": {"kind": "radial", "from": [0, 0], "to": [1, 0], "stops": [[0, "#ff0000"], [0.4, "#00ff00"], [1, "#0000ff"]]}}),
    ("fill", "a mask", None, lambda s, i: {"op": "fill", "id": i["b"], "on": "mask", "colour": "#808080"}),
    ("clear", "pixels", _paint_something, lambda s, i: {"op": "clear", "id": i["pt"], "on": "layer", "selection": RECT}),
    ("clear", "a mask", None, lambda s, i: {"op": "clear", "id": i["b"], "on": "mask", "selection": RECT}),
    ("add_cppn", "default", None, lambda s, i: {"op": "add_cppn", "seed": 5}),
    ("add_cppn", "a preset shape", None, lambda s, i: {"op": "add_cppn", "preset": "default", "seed": 6, "id": "c"}),
    ("add_image", "an imported image", None, lambda s, i: {"op": "add_image", "asset": i["img_asset"]}),
    ("add_text", "point text", None, lambda s, i: {"op": "add_text", "props": {"text": "New", "size": 12}, "transform": {"tx": 0.1}}),
    ("add_text", "paragraph above a layer", None, lambda s, i: {"op": "add_text", "props": {"text": "Wrap me", "box": [60, 40]}, "above": i["a"]}),
    ("set_text", "text", None, lambda s, i: {"op": "set_text", "id": i["tx"], "props": {"text": "Changed"}}),
    ("set_text", "style", None, lambda s, i: {"op": "set_text", "id": i["tx"], "props": {"size": 30, "color": "#ff0000", "align": "right"}}),
    ("rasterize_layer", "a CPPN", None, lambda s, i: {"op": "rasterize_layer", "id": i["b"]}),
    ("rasterize_layer", "an image", None, lambda s, i: {"op": "rasterize_layer", "id": i["img"]}),
    ("apply_mask", "a CPPN", None, lambda s, i: {"op": "apply_mask", "id": i["b"]}),
    ("apply_mask", "a pixel layer", _masked_paint, lambda s, i: {"op": "apply_mask", "id": i["pt"]}),
    ("apply_effects", "a CPPN", None, lambda s, i: {"op": "apply_effects", "id": i["a"]}),
    ("remove_layer", "a CPPN", None, lambda s, i: {"op": "remove_layer", "id": i["a"]}),
    ("remove_layer", "a network with its original", _anchor, lambda s, i: {"op": "remove_layer", "id": i["a"]}),
    ("remove_layer", "text", None, lambda s, i: {"op": "remove_layer", "id": i["tx"]}),
    ("duplicate_layer", "a CPPN with weights", _edit_weights, lambda s, i: {"op": "duplicate_layer", "id": i["a"]}),
    ("duplicate_layer", "an image", None, lambda s, i: {"op": "duplicate_layer", "id": i["img"]}),
    ("duplicate_layers", "two together", None, lambda s, i: {"op": "duplicate_layers", "copies": [{"id": i["a"]}, {"id": i["img"]}]}),
    ("paste_layers", "on top", _copy_a, lambda s, i: {"op": "paste_layers"}),
    ("paste_layers", "above a layer", _copy_a, lambda s, i: {"op": "paste_layers", "above": i["b"]}),
    ("merge_layers", "a trained network and others", _anchor, lambda s, i: {"op": "merge_layers", "ids": [i["a"], i["img"], i["tx"]]}),
    ("merge_layers", "into the one below", None, lambda s, i: {"op": "merge_layers", "ids": [i["b"]]}),
    ("merge_visible", "all", _anchor, lambda s, i: {"op": "merge_visible"}),
    ("stamp_visible", "on top", None, lambda s, i: {"op": "stamp_visible"}),
    ("remove_layer", "a group with a network", _grouped, lambda s, i: {"op": "remove_layer", "id": "g"}),
    ("duplicate_layer", "a group with a network", _grouped, lambda s, i: {"op": "duplicate_layer", "id": "g"}),
    ("merge_layers", "a group with a trained network", _grouped, lambda s, i: {"op": "merge_layers", "ids": ["g"]}),
    ("group", "a network and an image", _anchor, lambda s, i: {"op": "group", "ids": [i["a"], i["img"]]}),
    ("ungroup", "a group with an opacity", _grouped, lambda s, i: {"op": "ungroup", "id": "g"}),
    ("move_layers", "out of a group", _grouped, lambda s, i: {"op": "move_layers", "ids": [i["a"], i["tx"]], "group": ""}),
    ("place_layers", "a layer and a mask", _grouped, lambda s, i: {"op": "place_layers", "layers": {i["a"]: {"tx": 0.3}}, "masks": {"g": {"tx": 0.3}}}),
    ("transform_layers", "a group", _grouped, lambda s, i: {"op": "transform_layers", "ids": ["g"], "scale": 0.5, "rotate": 0.3, "move": [0.1, 0.2]}),
    ("move_layer", "to the top", None, lambda s, i: {"op": "move_layer", "id": i["a"], "index": 4}),
    ("select_pixels", "text", None, lambda s, i: {"op": "select_pixels", "id": i["tx"]}),
    ("select_pixels", "a mask, taken from a selection", lambda s, i: s.apply({"op": "set_selection", "selection": RECT}), lambda s, i: {"op": "select_pixels", "id": i["b"], "on": "mask", "mode": "subtract"}),
    ("paint", "the selection", None, lambda s, i: {"op": "paint", "on": "selection", "points": [[-0.5, 0.0], [0.5, 0.2]], "size": 0.4, "tip": {}}),
    ("set_canvas", "size, fit", None, lambda s, i: {"op": "set_canvas", "props": {"width_px": 96, "height_px": 48}}),
    ("set_canvas", "size, keep", None, lambda s, i: {"op": "set_canvas", "props": {"width_px": 40, "height_px": 40}, "layers": "keep"}),
    ("set_canvas", "background", None, lambda s, i: {"op": "set_canvas", "props": {"background": "#102030"}}),
    ("set_selection", "new", None, lambda s, i: {"op": "set_selection", "selection": {"shape": "ellipse", "box": [-0.5, -0.5, 0.5, 0.5]}, "label": "New selection"}),
]

# Known real bugs: (op, label) -> why. Each is xfail(strict): when fixed, the test fails until removed here.
KNOWN_BUGS: dict[tuple[str, str], str] = {}


def _same(a, b, path="") -> str | None:
    """None when equal, else where they differ. Tensors and arrays are compared exactly."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)) or a.shape != b.shape or not torch.equal(a.cpu(), b.cpu()):
            return path
        return None
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)) or a.shape != b.shape or not np.array_equal(a, b):
            return path
        return None
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{path} keys {sorted(set(a) ^ set(b), key=str)}"
        for k in a:
            if (d := _same(a[k], b[k], f"{path}/{k}")) is not None:
                return d
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return f"{path} length"
        for n, (x, y) in enumerate(zip(a, b)):
            if (d := _same(x, y, f"{path}[{n}]")) is not None:
                return d
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def _snapshot(s: Session) -> dict:
    """Everything an edit can touch: the saved document, every referenced picture's pixels, and for
    each CPPN layer its weights, restore points, kept original and training state."""
    import json

    from cppn_studio.document.model import CPPNLayer
    from cppn_studio.document.serialize import referenced_assets

    doc = json.loads(doc_to_json(s.doc))
    pixels = {a: s.ctx.assets.image(a).copy() for a in sorted(referenced_assets(s.doc))}
    nets = {}
    for layer in s.doc.layers:
        if isinstance(layer, CPPNLayer):
            nets[layer.id] = {
                "weights": {k: v.detach().cpu().clone() for k, v in s.ctx.nets.get(layer).state_dict().items()},
                "marks": s.ctx.nets.marks(layer.id),
                "anchor": s.ctx.nets.anchor(layer),
                "training": s.ctx.nets.training(layer),
            }
    return {"doc": doc, "pixels": pixels, "nets": nets}


def _example_id(example) -> str:
    return f"{example[0]}-{example[1]}"


def test_every_command_has_an_example():
    ops = {name[len("_op_"):] for name in dir(Session) if name.startswith("_op_")}
    covered = {e[0] for e in EXAMPLES} | set(NOT_UNDOABLE)
    assert sorted(ops - covered) == [], "add an example to EXAMPLES (or say in NOT_UNDOABLE why not)"
    assert sorted(covered - ops) == [], "an example for a command that does not exist"


def test_every_command_is_in_the_mcp_reference_too():
    from pathlib import Path

    reference = (Path(__file__).resolve().parents[1] / "docs" / "mcp.md").read_text(encoding="utf-8")
    ui_only = {"paste_layers"}  # the UI sends it; there is no MCP use for it (see test_version.py)
    assert sorted({e[0] for e in EXAMPLES if f"`{e[0]}`" not in reference} - ui_only) == []


def test_the_example_scene_changes_when_a_command_does(device, tmp_path):
    """Guards the guard: the snapshot sees a weight, a pixel and a document change."""
    s, ids = _scene(device, tmp_path)
    before = _snapshot(s)
    assert _same(before, _snapshot(s)) is None
    s.apply({"op": "set_weights", "id": ids["a"], "layer": 0, "neuron": 0, "input": 0, "value": 9.0})
    assert _same(before["nets"], _snapshot(s)["nets"]) is not None
    s.apply({"op": "fill", "id": ids["pt"], "on": "layer", "colour": "#ff0000"})
    assert _same(before["pixels"], _snapshot(s)["pixels"]) is not None


@pytest.mark.parametrize(
    "example",
    [pytest.param(e, id=_example_id(e), marks=[pytest.mark.xfail(strict=True, reason=KNOWN_BUGS[(e[0], e[1])])] if (e[0], e[1]) in KNOWN_BUGS else []) for e in EXAMPLES],
)
def test_one_command_is_one_undo_step(example, device, tmp_path):
    op, label, setup, make = example
    s, ids = _scene(device, tmp_path)
    if setup is not None:
        setup(s, ids)
        s.new_history()
    cmd = make(s, ids)
    assert cmd["op"] == op
    start = _snapshot(s)

    s.apply(cmd)
    after = _snapshot(s)
    assert _same(start, after) is not None, "the example command changed nothing"
    steps = len(s._undo)
    assert steps == 1 and s.state()["undo"]["canUndo"]

    assert s.undo()
    assert (where := _same(start, _snapshot(s))) is None, f"undo did not put back {where}"
    assert not s.state()["undo"]["canUndo"] and s.state()["undo"]["canRedo"]

    assert s.redo()
    assert (where := _same(after, _snapshot(s))) is None, f"redo did not put back {where}"

    assert s.undo()  # and once more: history is stable
    assert (where := _same(start, _snapshot(s))) is None, f"second undo did not put back {where}"
