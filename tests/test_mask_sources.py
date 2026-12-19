"""Masks made from another layer's picture, or the layer's own (plan item 8)."""

import pytest
import torch

from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import layer_rgba
from cppn_studio.document.serialize import doc_from_json, doc_to_json
from cppn_studio.net.coords import canvas_region
from cppn_studio.render.layer import render_layer, render_mask


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 40, "height_px": 30}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [16, 8], "z_dim": 4}})
    s.new_history()
    return s


def _fill(s, color="#ffffff", fill="solid"):
    """A layer of pixels filled with a colour, or a black-to-white ramp from left to right."""
    layer = s.apply({"op": "add_paint"})
    aspect = s.doc.canvas.width_px / s.doc.canvas.height_px
    how = {"colour": color} if fill == "solid" else {"gradient": {"kind": "linear", "from": [-aspect, 0], "to": [aspect, 0], "stops": [[0, "#000000"], [1, "#ffffff"]]}}
    s.apply({"op": "fill", "id": layer, "on": "layer", **how})
    return layer


def _region(s):
    return canvas_region(s.doc.canvas, 40, 30)


def _mask_of(s, layer_id):
    layer = next(l for l in s.doc.layers if l.id == layer_id)
    return render_mask(layer, s.doc.canvas, _region(s), s.ctx)


def test_a_mask_from_another_layer_reads_the_channel_picked(session):
    cppn = session.doc.layers[0].id
    red = _fill(session, color="#ff0000")
    for channel, want in [("r", 1.0), ("g", 0.0), ("alpha", 1.0), ("luma", 1 / 3)]:
        session.apply({"op": "set_mask", "id": cppn, "mask": {"layer": red, "channel": channel}})
        assert _mask_of(session, cppn) == pytest.approx(torch.full((30, 40), want), abs=1e-3), channel


def test_a_mask_from_a_gradient_follows_it_across_the_canvas(session):
    cppn = session.doc.layers[0].id
    ramp = _fill(session, fill="linear")
    session.apply({"op": "set_mask", "id": cppn, "mask": {"layer": ramp, "channel": "luma", "invert": True}})
    m = _mask_of(session, cppn)
    assert m[15, 2] > 0.8 and m[15, 37] < 0.2  # inverted: dark on the left shows


def test_the_source_layer_is_read_with_its_colour_settings(session):
    cppn = session.doc.layers[0].id
    red = _fill(session, color="#ff0000")
    session.apply({"op": "set_layer", "id": red, "props": {"adjust": {"invert": True}}})
    session.apply({"op": "set_mask", "id": cppn, "mask": {"layer": red, "channel": "r"}})
    assert _mask_of(session, cppn).max() < 1e-3


def test_a_layer_can_mask_itself_with_its_own_picture(session):
    cppn = session.doc.layers[0]
    session.apply({"op": "set_mask", "id": cppn.id, "mask": {"layer": cppn.id, "channel": "luma"}})
    own = render_layer(cppn, session.doc.canvas, _region(session), session.ctx)
    assert _mask_of(session, cppn.id) == pytest.approx(own[..., :3].mean(-1) * own[..., 3], abs=1e-4)


def test_the_mask_key_changes_when_the_source_changes(session):
    cppn = session.doc.layers[0].id
    red = _fill(session, color="#ff0000")
    session.apply({"op": "set_mask", "id": cppn, "mask": {"layer": red, "channel": "r"}})
    before = session.state()["maskKeys"][cppn]
    session.apply({"op": "fill", "id": red, "on": "layer", "colour": "#000000"})
    assert session.state()["maskKeys"][cppn] != before
    assert _mask_of(session, cppn).max() < 1e-3


def test_masks_that_would_read_each_other_in_a_loop_are_refused(session):
    a = session.doc.layers[0].id
    b = _fill(session)
    session.apply({"op": "set_mask", "id": a, "mask": {"layer": b, "channel": "luma"}})
    with pytest.raises(CommandError, match="loop"):
        session.apply({"op": "set_mask", "id": b, "mask": {"layer": a, "channel": "luma"}})


def test_a_mask_whose_layer_was_removed_shows_everything_until_undo(session):
    cppn = session.doc.layers[0].id
    black = _fill(session, color="#000000")
    session.apply({"op": "set_mask", "id": cppn, "mask": {"layer": black, "channel": "luma"}})
    session.apply({"op": "remove_layer", "id": black})
    assert _mask_of(session, cppn).min() == pytest.approx(1.0)
    session.undo()
    assert _mask_of(session, cppn).max() < 1e-3


def test_painting_a_layer_mask_paints_on_a_copy_of_what_it_shows(session):
    cppn = session.doc.layers[0].id
    white = _fill(session, color="#ffffff")
    session.apply({"op": "set_mask", "id": cppn, "mask": {"layer": white, "channel": "luma"}})
    session.apply({"op": "paint", "id": cppn, "points": [[0.0, 0.0], [0.1, 0.0]], "size": 0.2, "erase": True})
    mask = session.doc.layers[0].mask
    assert mask.layer == "" and mask.asset
    m = _mask_of(session, cppn)
    assert m[15, 20] < 0.5 and m[2, 2] > 0.9  # hidden under the stroke, still shown elsewhere


def test_compositing_uses_the_layer_mask(session):
    black = _fill(session, color="#000000")
    session.apply({"op": "set_mask", "id": session.doc.layers[0].id, "mask": {"layer": black, "channel": "luma"}})
    cppn = session.doc.layers[0]
    assert layer_rgba(cppn, session.doc.canvas, _region(session), session.ctx)[..., 3].max() < 1e-3


def test_the_source_survives_saving_and_old_masks_load_as_images(session):
    cppn = session.doc.layers[0].id
    red = _fill(session, color="#ff0000")
    session.apply({"op": "set_mask", "id": cppn, "mask": {"layer": red, "channel": "g"}})
    again = doc_from_json(doc_to_json(session.doc))
    assert again.layers[0].mask.layer == red and again.layers[0].mask.channel == "g"
    text = doc_to_json(session.doc).replace(f'"layer": "{red}"', '"asset": "abc"').replace('"asset": "",', "")
    assert doc_from_json(text).layers[0].mask.layer == ""


def test_unknown_channels_are_refused(session):
    cppn = session.doc.layers[0].id
    with pytest.raises(CommandError):
        session.apply({"op": "set_mask", "id": cppn, "mask": {"layer": cppn, "channel": "hue"}})


def test_a_copy_of_a_layer_that_masks_itself_masks_itself(session):
    cppn = session.doc.layers[0].id
    session.apply({"op": "set_mask", "id": cppn, "mask": {"layer": cppn, "channel": "luma"}})
    dup = session.apply({"op": "duplicate_layer", "id": cppn})
    copy_ = next(l for l in session.doc.layers if l.id == dup)
    assert copy_.mask.layer == dup


# --- the source layer's effects ---


def _edge(s):
    """A layer that is black on the left half and white on the right, with a hard edge."""
    layer = s.apply({"op": "add_paint"})
    stops = [[0, "#000000"], [0.5, "#000000"], [0.5001, "#ffffff"], [1, "#ffffff"]]
    s.apply({"op": "fill", "id": layer, "on": "layer", "gradient": {"kind": "linear", "from": [-4 / 3, 0], "to": [4 / 3, 0], "stops": stops}})
    return layer


def _blurred(s, layer, radius=0.3):
    return s.apply({"op": "add_effect", "id": layer, "kind": "blur", "params": {"radius": radius}})


def test_a_mask_made_from_a_blurred_layer_is_soft(session):
    cppn = session.doc.layers[0].id
    edge = _edge(session)
    session.apply({"op": "set_mask", "id": cppn, "mask": {"layer": edge, "channel": "luma"}})
    hard = _mask_of(session, cppn)
    _blurred(session, edge)
    soft = _mask_of(session, cppn)
    src = next(l for l in session.doc.layers if l.id == edge)
    want = layer_rgba(src, session.doc.canvas, _region(session), session.ctx).clone()
    assert soft == pytest.approx(want[..., :3].mean(-1) * want[..., 3], abs=1e-4)
    assert (hard - soft).abs().max() > 0.1 and ((soft > 0.1) & (soft < 0.9)).sum() > ((hard > 0.1) & (hard < 0.9)).sum()


def test_the_mask_key_changes_with_the_sources_effects(session):
    cppn = session.doc.layers[0].id
    edge = _edge(session)
    session.apply({"op": "set_mask", "id": cppn, "mask": {"layer": edge, "channel": "luma"}})
    plain = session.mask_key(session.doc.layers[0])
    fx = _blurred(session, edge, 0.05)
    keys = [session.mask_key(session.doc.layers[0])]
    session.apply({"op": "set_effect", "id": edge, "effect": fx, "props": {"params": {"radius": 0.1}}})
    keys.append(session.mask_key(session.doc.layers[0]))
    session.apply({"op": "set_layer", "id": edge, "props": {"effects_on": False}})
    keys.append(session.mask_key(session.doc.layers[0]))
    assert len({plain, keys[0], keys[1]}) == 3 and keys[2] == plain


def test_tiles_of_a_layer_masked_by_a_blurred_layer_match_the_whole(session):
    from cppn_studio.net.coords import iter_tiles

    cppn = session.doc.layers[0]
    edge = _edge(session)
    _blurred(session, edge)
    session.apply({"op": "set_mask", "id": cppn.id, "mask": {"layer": edge, "channel": "luma"}})
    region = _region(session)
    whole = layer_rgba(cppn, session.doc.canvas, region, session.ctx)
    for px0, py0, sub in iter_tiles(region, 16):
        tile = layer_rgba(cppn, session.doc.canvas, sub, session.ctx)
        assert (tile - whole[py0 : py0 + sub.height, px0 : px0 + sub.width]).abs().max() <= 1e-4
