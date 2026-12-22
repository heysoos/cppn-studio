"""The UI/engine contract: every command the UI can send is one the engine accepts.

The command names come from the `Command` union in frontend/src/protocol.ts. Each one is
applied, in the shape the UI builds it, to a small fresh session.
"""

import io
import re
from pathlib import Path

import pytest
from PIL import Image

from cppn_studio.app.session import Session

ROOT = Path(__file__).resolve().parents[1]

# engine commands the UI never sends (it sends their effect through other commands)
ENGINE_ONLY = {"transform_layers"}  # for the MCP tools: the UI works placements out itself and sends place_layers


def _ui_ops() -> set[str]:
    source = (ROOT / "frontend" / "src" / "protocol.ts").read_text(encoding="utf-8")
    start = source.index("export type Command =")
    end = source.index(";\n", source.index('op: "set_canvas"', start))
    ops = set(re.findall(r'\{\s*op:\s*"([a-z_]+)"', source[start:end]))
    assert len(ops) >= 30, f"the Command union parsed to only {len(ops)} commands"
    return ops


def _engine_ops() -> set[str]:
    return {name[len("_op_"):] for name in dir(Session) if name.startswith("_op_")}


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


SELECTION = {"shape": "rect", "box": [-1.0, -1.0, 0.0, 1.0]}
STROKE = {"points": [[-0.5, 0.0], [0.5, 0.2]], "size": 0.4, "opacity": 1.0, "erase": False}

# op -> the command as the UI builds it. `i` names the layers and things the setup made.
EXAMPLES = {
    "set_layer": lambda i: {"op": "set_layer", "id": i["a"], "props": {"opacity": 0.5, "transform": {"tx": 0.2}}},
    "set_net": lambda i: {"op": "set_net", "id": i["a"], "props": {"coord_scale": 3.0}},
    "set_train": lambda i: {"op": "set_train", "id": i["a"], "props": {"lr": 0.01, "resolution": 64}},
    "reseed": lambda i: {"op": "reseed", "id": i["a"], "seed": 7},
    "set_weights": lambda i: {"op": "set_weights", "id": i["a"], "layer": 0, "neuron": 0, "input": 0, "value": 0.5},
    "reset_weights": lambda i: {"op": "reset_weights", "id": i["a"], "to": "seed"},
    "scale_weights": lambda i: {"op": "scale_weights", "id": i["a"], "column": 0, "factor": 0.5},
    "set_rate": lambda i: {"op": "set_rate", "id": i["a"], "column": 1, "scale": 0.5},
    "reset_rates": lambda i: {"op": "reset_rates", "id": i["a"]},
    "set_z": lambda i: {"op": "set_z", "id": i["a"], "z": [0.1, 0.2, 0.3, 0.4]},
    "add_pixels": lambda i: {"op": "add_pixels", "above": i["a"]},
    "add_text": lambda i: {"op": "add_text", "props": {"text": "Hi"}, "transform": {"tx": 0.1}, "above": i["a"]},
    "set_text": lambda i: {"op": "set_text", "id": i["t"], "props": {"text": "Hello"}},
    "paint": lambda i: {"op": "paint", "id": i["p"], "on": "layer", "colour": "#ff8800", **STROKE},
    "fill": lambda i: {"op": "fill", "id": i["p"], "on": "layer", "colour": "#00ff00", "selection": SELECTION},
    "clear": lambda i: {"op": "clear", "id": i["p"], "on": "layer", "selection": SELECTION},
    "apply_preset": lambda i: {"op": "apply_preset", "id": i["a"], "name": "mine", "props": {"widths": [8, 8], "activation": "sine"}},
    "set_mask": lambda i: {"op": "set_mask", "id": i["b"], "mask": {"layer": i["a"], "channel": "luma"}},
    "set_mask_props": lambda i: {"op": "set_mask_props", "id": i["masked"], "props": {"invert": True}},
    "add_cppn": lambda i: {"op": "add_cppn", "seed": 3},
    "add_image": lambda i: {"op": "add_image", "asset": i["asset"]},
    "remove_layer": lambda i: {"op": "remove_layer", "id": i["b"]},
    "duplicate_layer": lambda i: {"op": "duplicate_layer", "id": i["a"]},
    "duplicate_layers": lambda i: {"op": "duplicate_layers", "copies": [{"id": i["a"], "copy": "a2", "above": i["b"]}, {"id": i["b"]}]},
    "rasterize_layer": lambda i: {"op": "rasterize_layer", "id": i["b"]},
    "apply_effects": lambda i: {"op": "apply_effects", "id": i["fx_layer"]},
    "apply_mask": lambda i: {"op": "apply_mask", "id": i["masked"]},
    "merge_layers": lambda i: {"op": "merge_layers", "ids": [i["a"], i["b"]]},
    "merge_visible": lambda i: {"op": "merge_visible"},
    "stamp_visible": lambda i: {"op": "stamp_visible"},
    "paste_layers": lambda i: {"op": "paste_layers", "above": i["a"]},
    "move_layer": lambda i: {"op": "move_layer", "id": i["a"], "index": 1},
    "move_layers": lambda i: {"op": "move_layers", "ids": [i["a"], i["t"]], "below": i["in_group"]},
    "group": lambda i: {"op": "group", "ids": [i["a"], i["b"]], "id": "made"},
    "ungroup": lambda i: {"op": "ungroup", "id": i["group"]},
    "place_layers": lambda i: {"op": "place_layers", "ids": [i["group"]], "layers": {i["in_group"]: {"tx": 0.1, "ty": 0.2}}, "masks": {i["group"]: {"tx": 0.1, "ty": 0.2}}},
    "fold_group": lambda i: {"op": "fold_group", "id": i["group"], "folded": True},
    "add_effect": lambda i: {"op": "add_effect", "id": i["a"], "kind": "blur", "params": {"radius": 0.01}},
    "set_effect": lambda i: {"op": "set_effect", "id": i["fx_layer"], "effect": i["fx"], "props": {"enabled": False}},
    "move_effect": lambda i: {"op": "move_effect", "id": i["fx_layer"], "effect": i["fx"], "to": 1},
    "remove_effect": lambda i: {"op": "remove_effect", "id": i["fx_layer"], "effect": i["fx"]},
    "set_canvas": lambda i: {"op": "set_canvas", "props": {"width_px": 60}, "layers": "keep"},
    "select_pixels": lambda i: {"op": "select_pixels", "id": i["p"], "on": "layer", "mode": "add"},
    "set_selection": lambda i: {"op": "set_selection", "selection": {"shape": "rect", "box": [-0.5, -0.5, 0.5, 0.5]}, "label": "New selection"},
}

# commands that may change nothing in this setup, or are no edits, so take no undo step
NO_UNDO_STEP = {"fold_group"}


def _build(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 40, "height_px": 40}})
    a = s.doc.layers[0].id
    s.apply({"op": "set_net", "id": a, "props": {"widths": [8, 8], "z_dim": 4}})
    b = s.apply({"op": "add_cppn", "seed": 2})
    masked = s.apply({"op": "add_cppn", "seed": 5})
    s.apply({"op": "set_mask", "id": masked, "mask": {"layer": a, "channel": "luma"}})
    p = s.apply({"op": "add_pixels"})
    s.apply({"op": "fill", "id": p, "on": "layer", "colour": "#0000ff"})  # something for clear to empty
    s.apply({"op": "set_rate", "id": a, "column": 1, "scale": 2.0})  # and for reset_rates to put back
    t = s.apply({"op": "add_text", "props": {"text": "Hi"}})
    fx_layer = s.apply({"op": "add_cppn", "seed": 6})
    fx = s.apply({"op": "add_effect", "id": fx_layer, "kind": "blur", "params": {"radius": 0.01}})
    s.apply({"op": "add_effect", "id": fx_layer, "kind": "blur", "params": {"radius": 0.02}})
    asset = s.import_asset(_png(), "red.png")["id"]
    in_group = s.apply({"op": "add_pixels"})
    group = s.apply({"op": "group", "ids": [in_group]})
    s.apply({"op": "set_mask", "id": group, "mask": {"asset": asset}})
    s.copy_layers([b])
    s.new_history()
    return s, {"a": a, "b": b, "masked": masked, "p": p, "t": t, "fx_layer": fx_layer, "fx": fx, "asset": asset, "group": group, "in_group": in_group}


def test_the_ui_command_list_was_parsed():
    assert {"set_layer", "paint", "set_canvas", "add_effect"} <= _ui_ops()


def test_every_command_the_ui_sends_has_an_engine_handler():
    assert sorted(_ui_ops() - _engine_ops()) == []


def test_every_engine_command_is_one_the_ui_sends_or_is_listed():
    assert sorted(_engine_ops() - _ui_ops() - ENGINE_ONLY) == []


def test_every_ui_command_has_an_example():
    assert sorted(_ui_ops() - set(EXAMPLES)) == []
    assert sorted(set(EXAMPLES) - _ui_ops()) == []


@pytest.mark.parametrize("op", sorted(EXAMPLES))
def test_the_engine_accepts_what_the_ui_sends(op, device, tmp_path):
    s, ids = _build(device, tmp_path)
    s.apply(EXAMPLES[op](ids))
    if op not in NO_UNDO_STEP:
        assert s.state()["undo"]["canUndo"], f"{op} took no undo step"
        assert s.undo()
