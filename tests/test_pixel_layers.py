"""Pixel layers (called paint layers before 0.3): a layer of pixels made in the app to draw on.

Saved as kind "pixels". Files from before, where such a layer was an image layer marked
`"paint": true`, open with it as a pixel layer. `add_pixels` adds one; `add_paint` still works."""

import json
import zipfile
from pathlib import Path

import pytest

from cppn_studio.app.session import CommandError, Session
from cppn_studio.document.model import ImageLayer
from cppn_studio.document.serialize import SCHEMA_VERSION, doc_from_json, doc_to_json
from cppn_studio.mcp.studio import Studio

ROOT = Path(__file__).resolve().parents[1]
STROKE = {"op": "paint", "on": "layer", "points": [[-0.2, 0.0], [0.2, 0.1]], "size": 0.1, "opacity": 1.0, "erase": False, "colour": "#ff0000"}


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [16, 8], "z_dim": 4}})
    s.apply({"op": "set_canvas", "props": {"width_px": 120, "height_px": 80}})
    s.new_history()
    return s


def _old(data: dict) -> dict:
    """The document as a version before the rename wrote it: schema 8, pixel layers as image layers
    marked `"paint": true`."""
    data = json.loads(json.dumps(data))
    data["schema"] = 8
    for layer in data["layers"]:
        if layer["kind"] == "pixels":
            layer["kind"], layer["paint"] = "image", True
        elif layer["kind"] == "image":
            layer["paint"] = False
    return data


def _old_project(s: Session, path: Path) -> Path:
    """Save `s` and rewrite its document.json the way a pre-rename version wrote it."""
    s.save(path)
    with zipfile.ZipFile(path) as z:
        files = {name: z.read(name) for name in z.namelist()}
    files["document.json"] = json.dumps(_old(json.loads(files["document.json"]))).encode()
    old = path.with_name(f"old-{path.name}")
    with zipfile.ZipFile(old, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return old


def _pixels(s: Session) -> ImageLayer:
    return next(l for l in s.doc.layers if isinstance(l, ImageLayer) and l.kind == "pixels")


# ------------------------------------------------------------------ commands


def test_add_pixels_adds_a_pixel_layer(session):
    made = session.apply({"op": "add_pixels"})
    layer = session.doc.layers[-1]
    assert layer.id == made and isinstance(layer, ImageLayer) and layer.kind == "pixels"
    assert layer.name == "Pixels 2"
    assert not hasattr(layer, "paint")
    assert session.state()["undo"]["undoLabel"] == "Add pixel layer"


def test_add_paint_is_still_understood(session):
    base = session.doc.layers[0].id
    made = session.apply({"op": "add_paint", "above": base, "id": "p1"})
    assert made == "p1" and session.doc.layers[1].kind == "pixels"
    assert session.state()["undo"]["undoLabel"] == "Add pixel layer"


def test_a_pixel_layer_is_painted_filled_and_cleared(session):
    made = session.apply({"op": "add_pixels"})
    session.apply({**STROKE, "id": made})
    session.apply({"op": "fill", "id": made, "on": "layer", "colour": "#00ff00", "selection": {"shape": "rect", "box": [-0.5, -0.5, 0.0, 0.0]}})
    session.apply({"op": "clear", "id": made, "selection": {"shape": "rect", "box": [0.0, 0.0, 0.3, 0.3]}})
    assert session.state()["undo"]["undoLabel"] == "Clear"
    assert session.doc.layers[-1].kind == "pixels"


def test_live_layers_are_not_pixel_layers(session):
    with pytest.raises(CommandError, match="live layer"):
        session.apply({"op": "fill", "id": session.doc.layers[0].id, "on": "layer", "colour": "#00ff00"})
    with pytest.raises(CommandError):
        session.apply({**STROKE, "id": session.doc.layers[0].id})


def test_rasterize_and_apply_mask_make_pixel_layers(session):
    base = session.doc.layers[0].id
    session.apply({"op": "rasterize_layer", "id": base})
    assert session.doc.layers[0].kind == "pixels"
    with pytest.raises(CommandError, match="already"):
        session.apply({"op": "rasterize_layer", "id": base})
    session.apply({"op": "add_cppn"})
    top = session.doc.layers[-1].id
    session.apply({"op": "set_mask", "id": top, "mask": {"layer": base, "channel": "luma"}})
    session.apply({"op": "apply_mask", "id": top})
    assert session.doc.layers[-1].kind == "pixels" and session.doc.layers[-1].mask is None


def test_undo_and_redo_across_adding_a_pixel_layer(session):
    made = session.apply({"op": "add_pixels"})
    session.apply({**STROKE, "id": made})
    assert session.undo() and session.undo()
    assert [l.kind for l in session.doc.layers] == ["cppn"]
    assert session.redo()
    assert session.doc.layers[-1].kind == "pixels" and session.doc.layers[-1].id == made
    assert session.redo() and session.state()["undo"]["undoLabel"] == "Paint"


def test_a_mask_read_from_a_pixel_layer(session):
    made = session.apply({"op": "add_pixels"})
    session.apply({**STROKE, "id": made})
    base = session.doc.layers[0].id
    session.apply({"op": "set_mask", "id": base, "mask": {"layer": made, "channel": "alpha"}})
    assert session.doc.layers[0].mask.layer == made
    session.apply({"op": "apply_mask", "id": base})
    assert session.doc.layers[0].kind == "pixels"


def test_copy_and_paste_keep_a_pixel_layer_a_pixel_layer(session):
    made = session.apply({"op": "add_pixels"})
    session.apply({**STROKE, "id": made})
    assert session.copy_layers([made]) == 1
    pasted = session.apply({"op": "paste_layers"})
    assert next(l for l in session.doc.layers if l.id == pasted).kind == "pixels"
    selection = {"shape": "rect", "box": [-0.3, -0.3, 0.3, 0.3]}
    assert session.copy_pixels(session.doc.layers[0].id, selection)
    pasted = session.apply({"op": "paste_layers"})
    assert next(l for l in session.doc.layers if l.id == pasted).kind == "pixels"


# ------------------------------------------------------------------ files


def test_a_pixel_layer_is_saved_as_kind_pixels(session, tmp_path):
    session.apply({"op": "add_pixels"})
    text = doc_to_json(session.doc)
    data = json.loads(text)
    assert data["schema"] == SCHEMA_VERSION >= 9
    assert [l["kind"] for l in data["layers"]] == ["cppn", "pixels"]
    assert all("paint" not in l for l in data["layers"])
    path = session.save(tmp_path / "new.cppn")
    with zipfile.ZipFile(path) as z:
        saved = json.loads(z.read("document.json"))
    assert saved["layers"][1]["kind"] == "pixels" and "paint" not in saved["layers"][1]


def test_an_old_document_opens_with_its_paint_layers_as_pixel_layers(session):
    made = session.apply({"op": "add_pixels"})
    old = _old(json.loads(doc_to_json(session.doc)))
    assert old["layers"][1] == {**old["layers"][1], "kind": "image", "paint": True}
    doc = doc_from_json(json.dumps(old))
    layer = doc.layers[1]
    assert isinstance(layer, ImageLayer) and layer.kind == "pixels" and layer.id == made and not hasattr(layer, "paint")
    again = json.loads(doc_to_json(doc))
    assert again["layers"][1]["kind"] == "pixels" and "paint" not in again["layers"][1]


def test_old_image_layers_stay_image_layers():
    old = {"schema": 8, "canvas": {"width_px": 64, "height_px": 64, "dpi": 72.0}, "layers": [
        {"id": "i1", "name": "Photo", "kind": "image", "asset": "a", "paint": False, "transform": {"tx": 0, "ty": 0, "rotation": 0, "scale_x": 1, "scale_y": 1}, "mask": None},
        {"id": "i2", "name": "Older", "kind": "image", "asset": "a", "transform": {"tx": 0, "ty": 0, "rotation": 0, "scale_x": 1, "scale_y": 1}, "mask": None},
        {"id": "p1", "name": "Hand-written", "kind": "paint", "asset": "a", "transform": {"tx": 0, "ty": 0, "rotation": 0, "scale_x": 1, "scale_y": 1}, "mask": None},
    ]}
    doc = doc_from_json(json.dumps(old))
    assert [l.kind for l in doc.layers] == ["image", "image", "pixels"]


def test_an_old_project_file_opens_and_saves_as_pixels(session, device, tmp_path):
    made = session.apply({"op": "add_pixels"})
    session.apply({**STROKE, "id": made})
    old = _old_project(session, tmp_path / "p.cppn")
    with zipfile.ZipFile(old) as z:
        assert '"paint": true' in z.read("document.json").decode()
    other = Session(device, tmp_path / "work2", tmp_path / "home2", seed=1)
    other.open(old)
    layer = other.doc.layers[1]
    assert layer.kind == "pixels" and layer.id == made
    other.apply({**STROKE, "id": made, "colour": "#0000ff"})  # paints as a pixel layer: grows, no error
    other.apply({"op": "fill", "id": made, "on": "layer", "colour": "#00ff00"})
    path = other.save(tmp_path / "resaved.cppn")
    with zipfile.ZipFile(path) as z:
        saved = json.loads(z.read("document.json"))
    assert saved["layers"][1]["kind"] == "pixels" and "paint" not in saved["layers"][1]


def test_an_old_recovery_file_restores_pixel_layers(session, device, tmp_path):
    made = session.apply({"op": "add_pixels"})
    session.apply({**STROKE, "id": made})
    old = _old_project(session, tmp_path / "r.cppn")
    session.apply({"op": "set_layer", "id": made, "props": {"opacity": 0.5}})
    recovery = session.autosave()
    old.replace(recovery)  # the recovery an older version left behind
    crashed = Session(device, tmp_path / "work2", tmp_path / "home", seed=9)
    assert crashed.state()["recovery"]
    crashed.recover(True)
    assert crashed.doc.layers[1].kind == "pixels"


# ------------------------------------------------------------------ MCP


def test_mcp_adds_pixel_layers_both_ways_and_lists_them(device, tmp_path):
    studio = Studio(device, tmp_path / "work", presets_home=tmp_path / "home", seed=4)
    studio.call("new_project", {"width": 200, "height": 120})
    studio.call("apply", {"commands": [{"op": "add_pixels", "id": "px"}, {**STROKE, "id": "px"}]})
    studio.call("apply", {"commands": [{"op": "add_paint", "id": "old"}]})
    assert [l.kind for l in studio.session.doc.layers] == ["cppn", "pixels", "pixels"]
    text = "\n".join(c["text"] for c in studio.call("get_document", {}) if c["type"] == "text")
    assert "pixels" in text and "paint" not in text
    out = tmp_path / "out.png"
    studio.call("export", {"path": str(out), "width": 200})
    assert out.is_file()


def test_the_mcp_reference_names_add_pixels_and_not_the_old_name():
    reference = (ROOT / "docs" / "mcp.md").read_text(encoding="utf-8")
    assert "`add_pixels`" in reference and "add_paint" not in reference
    assert "paint layer" not in reference.lower()
