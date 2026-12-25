"""Reframing: the canvas's edges move and the art stays. Every pixel inside both the old canvas and
the new one is what it was, whatever the layers are made of."""

import io
import json

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.serialize import doc_from_json, doc_to_json
from cppn_studio.net.coords import canvas_region
from cppn_studio.paint import selection as marquee

W, H = 120, 80


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": W, "height_px": H}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [16, 16, 3]}})
    s.new_history()
    return s


def _photo(s, size=(50, 30)):
    y, x = np.mgrid[0:size[1], 0:size[0]]
    rgb = np.stack([x * 255 // size[0], y * 255 // size[1], (x // 5 + y // 5) % 2 * 200], axis=-1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return s.import_asset(buf.getvalue(), "p.png")["id"]


def _cppn(s):
    return s.doc.layers[0].id


def _image(s):
    layer = s.apply({"op": "add_image", "asset": _photo(s)})
    s.apply({"op": "set_layer", "id": layer, "props": {"transform": {"tx": 0.2, "ty": -0.1, "rotation": 0.3, "scale": 0.8}}})
    return layer


def _pixels(s):
    layer = s.apply({"op": "add_pixels"})
    s.apply({"op": "paint", "id": layer, "on": "layer", "points": [[-0.7, 0.5], [0.8, -0.4]], "size": 0.3, "feather": 0.2, "opacity": 1, "erase": False, "colour": "#20c0ff"})
    return layer


def _text(s):
    return s.apply({"op": "add_text", "props": {"text": "Ab", "size": 9.0, "color": "#ff3300"}, "transform": {"tx": -0.4, "ty": 0.2, "rotation": 0.0, "scale": 1.0}})


def _group(s):
    a, b = _image(s), _pixels(s)
    group = s.apply({"op": "group", "ids": [a, b]})
    s.apply({"op": "add_effect", "id": group, "kind": "mirror", "params": {"centre": [0.1, 0.0]}})
    return group


def _masked(s):
    layer = _image(s)
    s.apply({"op": "set_mask", "id": layer, "mask": {"asset": _photo(s, (30, 40)), "channel": "luma", "linked": False}})
    return layer


def _linked_mask(s):
    layer = _masked(s)
    s.apply({"op": "set_mask_props", "id": layer, "props": {"linked": True}})
    return layer


def _image_input(s):
    s.apply({"op": "set_net", "id": _cppn(s), "props": {"image_inputs": [{"asset": _photo(s), "gain": 2.0}]}})


def _layer_input(s):
    source = _pixels(s)
    s.apply({"op": "set_net", "id": _cppn(s), "props": {"image_inputs": [{"asset": "", "layer": source, "gain": 2.0}]}})
    s.apply({"op": "set_layer", "id": source, "props": {"visible": False}})


def _with(make, kind, params):
    def build(s):
        s.apply({"op": "add_effect", "id": make(s), "kind": kind, "params": params})

    return build


KINDS = {
    "cppn": _cppn,
    "image": _image,
    "pixels": _pixels,
    "text": _text,
    "group": _group,
    "mask": _masked,
    "linked mask": _linked_mask,
    "image input": _image_input,
    "layer input": _layer_input,
    "blurred": _with(_pixels, "blur", {"radius": 0.03}),
    "blurred by default": _with(_pixels, "blur", {}),
    "blurred image": _with(_image, "blur", {"radius": 0.03}),
    "blurred text": _with(_text, "blur", {"radius": 0.02}),
    "twirled image": _with(_image, "twirl", {"centre": [0.2, 0.1]}),
    "mirrored": _with(_cppn, "mirror", {"centre": [0.1, 0.0]}),
    "halftone": _with(_cppn, "halftone", {"size": 0.08}),
    "pixelate": _with(_cppn, "pixelate", {"size": 0.08}),
    "grain": _with(_cppn, "grain", {"size": 0.02}),
}
# the new canvas [x, y, width, height], in the old one's pixels
FRAMES = {
    "grown on the right": (0, 0, 180, 80),
    "grown on the left and top": (-40, -30, 160, 110),
    "cropped off centre": (50, 10, 60, 60),
    "to portrait": (20, -20, 70, 140),
}


def _drawn(s) -> np.ndarray:
    with torch.no_grad():
        return composite_region(s.doc, canvas_region(s.doc.canvas), s.ctx).cpu().numpy()


def _frame(s, x, y, w, h):
    s.apply({"op": "set_canvas", "props": {"width_px": w, "height_px": h}, "layers": "keep", "offset": [x, y]})


def _shared(before, after, x, y, w, h, edge=0):
    """The pixels in both canvases, in each picture; `edge` leaves out a strip an effect reads past."""
    x0, y0, x1, y1 = max(x, 0) + edge, max(y, 0) + edge, min(x + w, W) - edge, min(y + h, H) - edge
    return before[y0:y1, x0:x1], after[y0 - y : y1 - y, x0 - x : x1 - x]


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("kind", KINDS)
def test_the_art_stays_as_it_was(session, kind, frame):
    KINDS[kind](session)
    before = _drawn(session)
    _frame(session, *FRAMES[frame])
    edge = 10 if kind.split()[0] in ("blurred", "halftone", "pixelate") else 0
    a, b = _shared(before, _drawn(session), *FRAMES[frame], edge=edge)
    # premultiplied: the colour of what is clear does not count. The input made from a layer is a picture of a set size
    diff = np.abs(np.concatenate([a[..., :3] * a[..., 3:] - b[..., :3] * b[..., 3:], a[..., 3:] - b[..., 3:]], axis=-1))
    assert diff.mean() < 4e-3 and np.percentile(diff, 98) < 0.03
    session.undo()
    assert np.abs(_drawn(session) - before).max() < 1e-5


def test_there_and_back_is_where_it_began(session):
    for make in (_text, _image_input, KINDS["blurred image"], KINDS["halftone"]):
        make(session)
    before = _drawn(session)
    _frame(session, -40, -30, 70, 160)
    _frame(session, 40, 30, W, H)
    assert np.abs(_drawn(session) - before).mean() < 1e-3


def test_the_selection_and_drawn_patches_go_with_the_art(session):
    layer = _cppn(session)
    session.apply({"op": "set_train", "id": layer, "props": {"drawn_patches": [[[0.0, 0.0], [0.5, 0.0], [0.5, 0.5]]]}})
    chosen = {"shape": "rect", "box": [-0.5, -0.5, 0.25, 0.5], "more": [{"shape": "ellipse", "box": [0.0, 0.0, 0.5, 0.5], "op": "add", "matrix": [0.9, 0.2, -0.2, 0.9, 0.1, 0.0]}]}
    session.apply({"op": "set_selection", "selection": chosen})
    x, y, w, h = FRAMES["to portrait"]
    before = marquee.coverage(session.doc.selection, W, H, W / H, ())
    _frame(session, x, y, w, h)
    after = marquee.coverage(session.doc.selection, w, h, w / h, ())
    a, b = _shared(before, after, x, y, w, h)
    assert np.abs(a - b).mean() < 1e-3
    got = session.doc.layers[0].train.drawn_patches[0]
    want = [((px * H / 2 + W / 2 - x - w / 2) / (h / 2), (py * H / 2 + H / 2 - y - h / 2) / (h / 2)) for px, py in [(0, 0), (0.5, 0), (0.5, 0.5)]]
    assert np.allclose(got, want)


def test_effect_settings_are_left_as_the_user_set_them(session):
    layer = _pixels(session)
    session.apply({"op": "add_effect", "id": layer, "kind": "blur", "params": {"radius": 0.03}})
    _frame(session, 0, 0, W, 4 * H)
    assert session.doc.layers[-1].effects[0].params == {"radius": 0.03}


def test_a_rasterized_layer_keeps_its_effects_as_they_look(session):
    layer = _image(session)
    session.apply({"op": "add_effect", "id": layer, "kind": "blur", "params": {"radius": 0.05}})
    _frame(session, 0, 0, W, 2 * H)
    before = _drawn(session)
    session.apply({"op": "rasterize_layer", "id": layer})
    assert np.abs(_drawn(session) - before).mean() < 5e-3


def test_without_an_offset_it_is_centred(session):
    _image(session)
    before = _drawn(session)
    session.apply({"op": "set_canvas", "props": {"width_px": W + 40, "height_px": H + 20}, "layers": "keep"})
    a, b = _shared(before, _drawn(session), -20, -10, W + 40, H + 20)
    assert np.abs(a - b).mean() < 1e-3


@pytest.mark.parametrize("bad", [[1], "ab", [0.5, 0], [float("nan"), 0], [True, 0]])
def test_an_offset_is_two_whole_pixels(session, bad):
    with pytest.raises(CommandError):
        session.apply({"op": "set_canvas", "props": {"width_px": 60}, "layers": "keep", "offset": bad})
    assert session.doc.canvas.width_px == W


def test_an_offset_goes_only_with_keep(session):
    with pytest.raises(CommandError):
        session.apply({"op": "set_canvas", "props": {"width_px": 60}, "offset": [0, 0]})


def test_only_files_that_need_it_ask_for_this_version(session):
    _image_input(session)
    plain = json.loads(doc_to_json(session.doc))
    assert "reach" not in plain["canvas"]
    assert "fit" not in plain["layers"][0]["net"]["image_inputs"][0] and "origin" not in plain["canvas"]
    assert plain["schema"] < 18
    _frame(session, 50, 10, 60, 60)
    text = doc_to_json(session.doc)
    assert json.loads(text)["schema"] == 18
    again = doc_from_json(text)
    assert again.canvas == session.doc.canvas and again.layers[0].net.image_inputs == session.doc.layers[0].net.image_inputs


def test_the_surroundings_are_what_a_larger_canvas_would_show(session):
    for make in (_image, KINDS["blurred"]):
        make(session)
    doc = session.doc
    still = session.surroundings((-40, -30, 160, 110), 160, 110)
    assert session.doc is doc and (doc.canvas.width_px, doc.canvas.height_px) == (W, H)
    _frame(session, -40, -30, 160, 110)
    real = _drawn(session)
    assert still.shape == (110, 160, 4) and still.dtype == np.uint8
    assert np.abs(still[..., 3] / 255 - real[..., 3]).mean() < 5e-3


def test_the_surroundings_come_over_http(session):
    from fastapi.testclient import TestClient

    from cppn_studio.app.server import create_app

    with TestClient(create_app(session, None), base_url="http://127.0.0.1", headers={"host": "127.0.0.1"}) as client:
        reply = client.get("/api/surroundings?x=-40&y=-30&w=160&h=110&width=80&height=55")
        assert reply.status_code == 200 and Image.open(io.BytesIO(reply.content)).size == (80, 55)
        assert client.get("/api/surroundings?x=0&y=0&w=0&h=110&width=80&height=55").status_code == 400
        assert client.get("/api/surroundings?x=0&y=0&w=10&h=10&width=80000&height=55").status_code == 400


@pytest.mark.parametrize("frame", FRAMES)
def test_a_mirror_comes_out_as_the_preview_showed_it(session, frame):
    """The preview is of a far larger canvas: what is let in has its reflection there, and so it must here."""
    session.apply({"op": "add_effect", "id": _cppn(session), "kind": "mirror", "params": {"centre": [0.0, 0.0]}})
    wide = session.surroundings((-120, -120, 360, 320), 360, 320) / 255
    x, y, w, h = FRAMES[frame]
    _frame(session, x, y, w, h)
    assert np.abs(wide[y + 120 : y + 120 + h, x + 120 : x + 120 + w] - _drawn(session)).mean() < 4e-3


def test_a_reframed_canvas_exports_as_it_shows(session, tmp_path):
    from cppn_studio.export.export import export_document
    from cppn_studio.export.options import ExportOptions

    for kind, params in (("mirror", {"centre": [0.0, 0.0]}), ("halftone", {"size": 0.08}), ("blur", {"radius": 0.02})):
        session.apply({"op": "add_effect", "id": _cppn(session), "kind": kind, "params": params})
    _text(session)
    _frame(session, 40, -10, 100, 90)
    export_document(session.doc, session.ctx, tmp_path / "out.png", ExportOptions(100, 90, format="png8", alpha=True, tile=32))
    out = np.asarray(Image.open(tmp_path / "out.png")).astype(np.float32) / 255
    assert np.abs(out - _drawn(session)).mean() < 5e-3
