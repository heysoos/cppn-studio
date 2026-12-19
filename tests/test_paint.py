"""Painting with a brush: on a layer's mask, on an image or paint layer, and layers that mask the one below."""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.net.coords import canvas_region
from cppn_studio.paint.brush import stroke_coverage

W, H = 60, 40  # the size the tests look at the 3:2 canvas in


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [16, 8], "z_dim": 4}})
    s.new_history()
    return s


def _alpha(s):
    return composite_region(s.doc, canvas_region(s.doc.canvas, W, H), s.ctx)[..., 3]


def _image(s):
    return composite_region(s.doc, canvas_region(s.doc.canvas, W, H), s.ctx)


def _stroke(s, layer_id, points, **kw):
    cmd = {"op": "paint", "id": layer_id, "on": "mask", "points": points, "size": 0.5, "feather": 0.0, "opacity": 1.0, "erase": True, **kw}
    s.apply(cmd)


def test_a_stroke_covers_its_width_and_feathers_at_the_edge(device):
    hard = stroke_coverage(40, 60, [[10.0, 20.0], [50.0, 20.0]], radius=6.0, feather=0.0, device=device)
    assert hard[20, 30] == 1 and hard[20, 8] == 1 and hard[5, 30] == 0 and hard[20, 58] == 0
    soft = stroke_coverage(40, 60, [[10.0, 20.0], [50.0, 20.0]], radius=6.0, feather=1.0, device=device)
    assert soft[20, 30] > 0.9 and 0.2 < soft[17, 30] < 0.8 and soft[12, 30] == 0
    dot = stroke_coverage(40, 60, [[30.0, 20.0]], radius=4.0, feather=0.0, device=device)
    assert dot[20, 30] == 1 and dot[20, 40] == 0


def test_painting_on_a_layer_without_a_mask_gives_it_one_and_hides_the_stroke(session):
    layer_id = session.doc.layers[0].id
    assert float(_alpha(session).min()) == 1
    _stroke(session, layer_id, [[-0.6, 0.0], [0.6, 0.0]])  # a horizontal bar through the middle
    alpha = _alpha(session)
    assert float(alpha[H // 2, W // 2]) < 0.02 and float(alpha[2, W // 2]) > 0.98 and float(alpha[H // 2, 1]) > 0.98
    mask = session.doc.layers[0].mask
    assert mask is not None and mask.linked and not mask.invert and session.state()["undo"]["undoLabel"] == "Paint mask"  # it moves with its layer

    _stroke(session, layer_id, [[0.0, 0.0]], erase=False)  # paint the middle back in
    assert float(_alpha(session)[H // 2, W // 2]) > 0.98 and float(_alpha(session)[H // 2, W // 2 - 12]) < 0.02
    session.undo()
    session.undo()
    assert session.doc.layers[0].mask is None and float(_alpha(session).min()) == 1


def test_brush_opacity_and_feather_soften_the_mask(session):
    layer_id = session.doc.layers[0].id
    _stroke(session, layer_id, [[0.0, 0.0]], opacity=0.5, size=1.0)
    assert float(_alpha(session)[H // 2, W // 2]) == pytest.approx(0.5, abs=0.02)
    _stroke(session, layer_id, [[0.0, 0.0]], opacity=0.5, size=1.0)  # a second pass builds up
    assert float(_alpha(session)[H // 2, W // 2]) == pytest.approx(0.25, abs=0.02)
    session.undo()
    session.undo()
    _stroke(session, layer_id, [[0.0, 0.0]], feather=1.0, size=1.6)
    row = _alpha(session)[H // 2]
    assert float(row[W // 2]) < 0.05 and 0.2 < float(row[W // 2 + 8]) < 0.8 and float(row[W - 1]) > 0.98


def test_an_imported_mask_keeps_its_look_when_painted_on(session):
    layer_id = session.doc.layers[0].id
    grey = np.zeros((40, 60), np.uint8)
    grey[:, :30] = 255  # left half shows
    buf = io.BytesIO()
    Image.fromarray(grey).save(buf, format="PNG")
    asset = session.import_asset(buf.getvalue(), "m.png")["id"]
    session.apply({"op": "set_mask", "id": layer_id, "mask": {"asset": asset, "channel": "luma", "invert": True}})
    before = _alpha(session)
    _stroke(session, layer_id, [[1.0, -0.8]], size=0.2)  # a dab in the showing (right) half, near the top
    after = _alpha(session)
    assert float(after[4, 50]) < 0.05 < 0.95 < float(before[4, 50])
    same = [c for c in range(W) if abs(c - W // 2) > 2]  # away from the dab and the mask's own edge it is the same mask
    assert torch.allclose(after[30:, same], before[30:, same], atol=0.03)
    assert session.doc.layers[0].mask.invert is False


def test_a_paint_layer_takes_colour_and_can_be_erased(session):
    paint = session.apply({"op": "add_paint"})
    layer = session.doc.layers[-1]
    assert layer.kind == "image" and layer.name.startswith("Paint") and float(_alpha(session).min()) == 1
    only = lambda: composite_region(type(session.doc)(session.doc.canvas, [session.doc.layers[-1]]), canvas_region(session.doc.canvas, W, H), session.ctx)  # noqa: E731
    assert float(only()[..., 3].max()) == 0
    session.apply({"op": "paint", "id": paint, "on": "layer", "points": [[-0.5, 0.0], [0.5, 0.0]], "size": 0.4, "feather": 0, "opacity": 1, "erase": False, "colour": "#ff0000"})
    px = only()[H // 2, W // 2]
    assert px.tolist() == pytest.approx([1, 0, 0, 1], abs=0.02) and float(only()[2, 2, 3]) == 0
    session.apply({"op": "paint", "id": paint, "on": "layer", "points": [[0.0, 0.0]], "size": 0.4, "feather": 0, "opacity": 1, "erase": True})
    assert float(only()[H // 2, W // 2, 3]) < 0.02 < 0.98 < float(only()[H // 2, W // 2 - 10, 3])
    assert session.state()["undo"]["undoLabel"] == "Erase"


def test_painting_lands_under_the_cursor_on_a_moved_and_scaled_layer(session):
    paint = session.apply({"op": "add_paint"})
    session.apply({"op": "set_layer", "id": paint, "props": {"transform": {"tx": 0.6, "ty": -0.3, "scale": 0.5}}})
    session.apply({"op": "paint", "id": paint, "on": "layer", "points": [[0.6, -0.3]], "size": 0.2, "feather": 0, "opacity": 1, "erase": False, "colour": "#ffffff"})
    region = canvas_region(session.doc.canvas, W, H)
    out = composite_region(type(session.doc)(session.doc.canvas, [session.doc.layers[-1]]), region, session.ctx)[..., 3]
    y, x = np.unravel_index(int(out.argmax()), out.shape)
    assert abs(x - (0.6 / 1.5 + 1) / 2 * W) <= 1.5 and abs(y - (-0.3 + 1) / 2 * H) <= 1.5
    assert float(out.sum()) == pytest.approx(3.14159 * (0.1 / 2 * H) ** 2, rel=0.35)  # the size is in canvas units, whatever the layer's scale


def test_a_layer_clipped_to_the_one_below_shows_only_where_that_layer_does(session):
    cppn = session.doc.layers[0].id
    paint = session.apply({"op": "add_paint"})
    session.apply({"op": "paint", "id": paint, "on": "layer", "points": [[-0.6, 0.0], [0.6, 0.0]], "size": 0.5, "feather": 0, "opacity": 1, "erase": False, "colour": "#ffffff"})
    session.apply({"op": "move_layer", "id": paint, "index": 0})  # the painted shape underneath, the pattern above it
    plain = composite_region(type(session.doc)(session.doc.canvas, [session.doc.layers[1]]), canvas_region(session.doc.canvas, W, H), session.ctx)
    assert float(_alpha(session).min()) == 1
    session.apply({"op": "set_layer", "id": cppn, "props": {"clip": True}})
    assert session.state()["undo"]["undoLabel"] == "Clip to the layer below"
    out = _image(session)
    assert float(out[H // 2, W // 2, 3]) > 0.98 and float(out[2, W // 2, 3]) < 0.02  # the pattern shows only on the painted bar
    assert torch.allclose(out[H // 2, W // 2, :3], plain[H // 2, W // 2, :3], atol=0.02)  # and covers the white paint there

    session.apply({"op": "set_layer", "id": paint, "props": {"visible": False}})  # hiding the base hides what is clipped to it
    assert float(_alpha(session).max()) == 0
    with pytest.raises(CommandError, match="below"):
        session.apply({"op": "set_layer", "id": paint, "props": {"clip": True}})


def test_a_document_saved_with_the_earlier_mask_flag_still_opens(session):
    from cppn_studio.document.serialize import doc_from_json, doc_to_json
    import json

    data = json.loads(doc_to_json(session.doc))
    data["layers"][0]["mask_below"] = False
    del data["layers"][0]["clip"]
    assert doc_from_json(json.dumps(data)).layers[0].clip is False


def test_only_image_layers_take_paint_directly(session):
    with pytest.raises(CommandError, match="mask"):
        session.apply({"op": "paint", "id": session.doc.layers[0].id, "on": "layer", "points": [[0, 0]], "size": 0.2, "feather": 0, "opacity": 1, "erase": False})
    with pytest.raises(CommandError):
        session.apply({"op": "paint", "id": session.doc.layers[0].id, "on": "mask", "points": [], "size": 0.2, "feather": 0, "opacity": 1, "erase": True})


def test_a_layers_mask_can_be_fetched_as_a_small_picture(session):
    from fastapi.testclient import TestClient

    from cppn_studio.app.server import create_app

    layer_id = session.doc.layers[0].id
    with TestClient(create_app(session, None), base_url="http://127.0.0.1", headers={"host": "127.0.0.1"}) as client:
        assert client.get(f"/api/layers/{layer_id}/mask").status_code == 404
        _stroke(session, layer_id, [[-0.6, 0.0], [0.6, 0.0]])
        reply = client.get(f"/api/layers/{layer_id}/mask?size=60")
        assert reply.status_code == 200
        grey = np.asarray(Image.open(io.BytesIO(reply.content)).convert("L"))
        assert grey.shape == (H, W) and grey[H // 2, W // 2] < 10 and grey[2, 2] > 245


def test_changing_the_canvas_shape_redraws_images_and_masks(session):
    paint = session.apply({"op": "add_paint"})
    _stroke(session, session.doc.layers[0].id, [[0.0, 0.0]])
    before = session.state()
    session.apply({"op": "set_canvas", "props": {"width_px": 200, "height_px": 300}})  # an image is fitted to the canvas, so its picture changed
    after = session.state()
    assert after["renderKeys"][paint] != before["renderKeys"][paint]
    layer_id = session.doc.layers[0].id
    assert after["maskKeys"][layer_id] != before["maskKeys"][layer_id]


def _moved(session, layer_id):
    session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0.5, "ty": -0.2, "rotation": 0.4, "scale": 0.8}}})


def test_linking_a_mask_to_its_layer_leaves_it_where_it_is(session):
    layer_id = session.doc.layers[0].id
    _moved(session, layer_id)  # the layer was moved long before the mask was drawn
    _stroke(session, layer_id, [[-0.6, 0.1], [0.4, 0.3]])
    drawn = _alpha(session)
    session.apply({"op": "set_mask_props", "id": layer_id, "props": {"linked": False}})  # pinned to the canvas instead
    assert not session.doc.layers[0].mask.linked and torch.allclose(_alpha(session), drawn, atol=0.03)  # no jump
    session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0.7}}})
    session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0.5}}})
    assert torch.allclose(_alpha(session), drawn, atol=0.03)  # the layer moved under it and back; the mask stayed
    session.apply({"op": "set_mask_props", "id": layer_id, "props": {"linked": True}})
    assert session.doc.layers[0].mask.linked and torch.allclose(_alpha(session), drawn, atol=0.03)  # no jump

    session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0.9}}})  # from now on it follows the layer
    shifted = _alpha(session)
    assert not torch.allclose(shifted, drawn, atol=0.03)
    session.apply({"op": "set_mask_props", "id": layer_id, "props": {"linked": False}})  # and letting go leaves it where it has got to
    assert not session.doc.layers[0].mask.linked and torch.allclose(_alpha(session), shifted, atol=0.03)


def test_a_painted_mask_that_moves_with_its_layer_does_not_crop_it(session):
    layer_id = session.doc.layers[0].id
    _stroke(session, layer_id, [[0.0, 0.0]], size=0.2)
    session.apply({"op": "set_mask_props", "id": layer_id, "props": {"linked": True}})
    session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 1.0}}})
    alpha = _alpha(session)
    assert float(alpha[H // 2, 3]) > 0.98  # the left of the canvas is past the mask's own edge now: still showing
    assert float(alpha[H // 2, W // 2 + 20]) < 0.05  # the dab went with the layer (1.0 of 1.5 to the right)


def test_painting_a_linked_mask_keeps_it_linked_and_lands_under_the_cursor(session):
    layer_id = session.doc.layers[0].id
    _stroke(session, layer_id, [[0.0, 0.0]], size=0.2)
    session.apply({"op": "set_mask_props", "id": layer_id, "props": {"linked": True}})
    _moved(session, layer_id)
    raster = session.ctx.assets.size(session.doc.layers[0].mask.asset)
    _stroke(session, layer_id, [[0.5, -0.2]], size=0.2)  # where the mask's middle has moved to: painted straight onto it
    assert session.ctx.assets.size(session.doc.layers[0].mask.asset) == raster and session.doc.layers[0].mask.transform.tx == 0
    assert float(_alpha(session)[round((-0.2 + 1) / 2 * H), round((0.5 / 1.5 + 1) / 2 * W)]) < 0.05
    _stroke(session, layer_id, [[-1.0, 0.6]], size=0.3)
    mask = session.doc.layers[0].mask
    assert mask.linked
    alpha = _alpha(session)
    assert float(alpha[round((0.6 + 1) / 2 * H), round((-1.0 / 1.5 + 1) / 2 * W)]) < 0.05

    _stroke(session, layer_id, [[-1.45, -0.95]], size=0.2)  # a corner the moved mask no longer reaches: it is redrawn to cover it
    after = _alpha(session)
    assert session.doc.layers[0].mask.linked and float(after[1, 1]) < 0.05
    assert float(after[round((0.6 + 1) / 2 * H), round((-1.0 / 1.5 + 1) / 2 * W)]) < 0.05  # and nothing drawn before is lost


def _arranged(session):
    """A document with every kind of placement: a moved pattern with a linked mask, a moved photo, a paint layer."""
    cppn = session.doc.layers[0].id
    session.apply({"op": "set_layer", "id": cppn, "props": {"transform": {"tx": -0.3, "ty": 0.2, "scale": 0.7, "rotation": 0.3}}})
    _stroke(session, cppn, [[-0.9, -0.5], [0.2, 0.4]], size=0.4)
    session.apply({"op": "set_mask_props", "id": cppn, "props": {"linked": True}})
    y, x = np.mgrid[0:40, 0:80] / 40
    buf = io.BytesIO()
    Image.fromarray((np.stack([x / 2, y, 1 - y], -1) * 255).astype(np.uint8)).save(buf, format="PNG")
    photo = session.apply({"op": "add_image", "asset": session.import_asset(buf.getvalue(), "wide.png")["id"]})
    session.apply({"op": "set_layer", "id": photo, "props": {"opacity": 0.7, "transform": {"tx": 0.6, "ty": -0.4, "scale": 0.5}}})
    _stroke(session, photo, [[0.6, -0.4]], size=0.3)
    session.apply({"op": "set_mask_props", "id": photo, "props": {"linked": False}})  # a mask pinned to the canvas, on the photo
    paint = session.apply({"op": "add_paint"})
    session.apply({"op": "paint", "id": paint, "on": "layer", "points": [[-1.0, 0.7], [1.0, 0.6]], "size": 0.2, "feather": 0.5, "opacity": 1, "erase": False, "colour": "#20c0ff"})


def _native(session, scale=1.0):
    c = session.doc.canvas
    return composite_region(session.doc, canvas_region(c, round(c.width_px * scale), round(c.height_px * scale)), session.ctx)


def test_a_bigger_canvas_keeps_every_layer_where_and_as_big_as_it_was(session):
    _arranged(session)
    before = _native(session)  # 300 x 200
    session.apply({"op": "set_canvas", "props": {"width_px": 500, "height_px": 400}, "layers": "keep"})
    after = _native(session)[100:300, 100:400]  # the same 300 x 200 pixels, now in the middle
    assert float((after - before).abs().mean()) < 0.01
    session.undo()
    assert float((_native(session) - before).abs().mean()) < 1e-6


def test_a_new_canvas_shape_scales_the_arrangement_to_fit(session):
    _arranged(session)
    before = _native(session)  # 300 x 200
    session.apply({"op": "set_canvas", "props": {"width_px": 600, "height_px": 900}})  # portrait, twice as wide: everything doubles
    after = _native(session, 0.5)  # 300 x 450
    assert after.shape[:2] == (450, 300)
    assert float((after[125:325] - before).abs().mean()) < 0.01  # the old picture, whole, across the middle
    session.apply({"op": "set_canvas", "props": {"width_px": 1200, "height_px": 1800}})  # only more pixels: nothing moves
    assert float((_native(session, 0.25)[125:325] - before).abs().mean()) < 0.01


def test_a_paint_layer_can_be_painted_anywhere_after_the_canvas_changed(session):
    paint = session.apply({"op": "add_paint"})
    stroke = {"op": "paint", "id": paint, "on": "layer", "size": 0.3, "feather": 0, "opacity": 1, "erase": False, "colour": "#ffffff"}
    session.apply({**stroke, "points": [[0.0, 0.0]]})
    session.apply({"op": "set_canvas", "props": {"width_px": 200, "height_px": 300}})  # the layer's raster is now a band across the middle
    session.apply({**stroke, "points": [[0.0, -0.85]]})  # above that band
    c = session.doc.canvas
    out = composite_region(type(session.doc)(c, [session.doc.layers[-1]]), canvas_region(c, 40, 60), session.ctx)[..., 3]
    assert float(out[round((1 - 0.85) / 2 * 60), 20]) > 0.9 and float(out[30, 20]) > 0.9  # the new dab, and the old one still there
    assert float(out[45, 20]) == 0


def test_masks_painted_before_fill_existed_show_past_their_edge_once_reopened(session, tmp_path):
    layer_id = session.doc.layers[0].id
    _stroke(session, layer_id, [[0.0, 0.0]], size=0.3)
    session.doc.layers[0].mask.fill = 0.0  # as an earlier version saved it
    grey = io.BytesIO()
    Image.fromarray(np.full((40, 60), 255, np.uint8)).save(grey, format="PNG")
    photo = session.apply({"op": "add_image", "asset": session.import_asset(_png_bytes(), "p.png")["id"]})
    session.apply({"op": "set_mask", "id": photo, "mask": {"asset": session.import_asset(grey.getvalue(), "m.png")["id"], "channel": "luma"}})
    session.save(tmp_path / "old.cppn")
    session.new(300, 200, 300.0)
    session.open(tmp_path / "old.cppn")
    assert session.doc.layers[0].mask.fill == 1.0  # the painted one
    assert session.doc.layers[1].mask.fill == 0.0  # an imported mask keeps hiding what is outside it
    session.apply({"op": "set_canvas", "props": {"width_px": 200, "height_px": 300}})
    alpha = composite_region(type(session.doc)(session.doc.canvas, [session.doc.layers[0]]), canvas_region(session.doc.canvas, 40, 60), session.ctx)[..., 3]
    assert float(alpha[3, 20]) > 0.98 and float(alpha[57, 20]) > 0.98 and float(alpha[30, 20]) < 0.05  # the new room shows; the dab is still hidden


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (30, 20), (10, 200, 90)).save(buf, format="PNG")
    return buf.getvalue()
