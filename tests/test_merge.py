"""Merge, Merge visible and Stamp visible: one pixel layer that looks as its layers did together."""

import random

import numpy as np
import pytest
import torch

from cppn_studio.app import merge as module
from cppn_studio.app.merge import BLENDED, READ, STAMPED, picked, showing
from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.model import CPPNLayer, Transform
from cppn_studio.document.serialize import doc_to_json
from cppn_studio.net.coords import canvas_region

W, H = 300, 200


@pytest.fixture
def s(device, tmp_path, monkeypatch):
    """Three layers: "a" a network over the canvas, "b" one with a transparency output, "t" text."""
    monkeypatch.setattr(module, "PICTURE_PX", W)  # the look is compared at the canvas's own size: quicker
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": W, "height_px": H}})
    first = s.doc.layers[0].id
    s.apply({"op": "add_cppn", "id": "a", "seed": 3})
    s.apply({"op": "remove_layer", "id": first})
    s.apply({"op": "add_cppn", "id": "b", "seed": 8})
    s.apply({"op": "add_text", "id": "t", "props": {"text": "Bloom", "size": 14, "color": "#ff4060"}, "transform": {"tx": -0.9}})
    for i in ("a", "b"):
        s.apply({"op": "set_net", "id": i, "props": {"widths": [12, 8], "z_dim": 4, "alpha": i == "b"}})
        s.apply({"op": "set_layer", "id": i, "props": {"name": i}})
    s.new_history()
    return s


def look(s, target=False, size=(W, H)):
    """The picture, premultiplied: under a clear pixel the colour is anything."""
    with torch.no_grad():
        rgba = composite_region(s.doc, canvas_region(s.doc.canvas, *size), s.ctx, target=target)
    return torch.cat([rgba[..., :3] * rgba[..., 3:], rgba[..., 3:]], dim=-1)


def levels(before, after):
    return float((before - after).abs().max()) * 255


def ids(s):
    return [l.id for l in s.doc.layers]


def layer(s, i):
    return next(l for l in s.doc.layers if l.id == i)


def props(s, i, **kw):
    s.apply({"op": "set_layer", "id": i, "props": kw})


def merge(s, *which):
    s.notes.clear()
    return s.apply({"op": "merge_layers", "ids": list(which)})


# ---------------------------------------------------------------- the result


def test_merged_layers_become_one_pixel_layer_that_looks_the_same(s):
    s.apply({"op": "add_effect", "id": "t", "kind": "drop_shadow"})
    s.apply({"op": "paint", "id": "b", "on": "mask", "points": [[-0.6, 0.1], [0.4, 0.3]], "size": 0.5, "opacity": 0.8, "erase": True})
    props(s, "b", opacity=0.6, blend="multiply")
    before = look(s)
    assert merge(s, "a", "t", "b") == "a"
    out = s.doc.layers[0]
    assert ids(s) == ["a"] and s.notes == []
    assert (out.kind, out.name[:5], out.blend, out.opacity, out.mask, out.effects, out.clip, out.visible) == ("pixels", "Bloom", "normal", 1.0, None, [], False, True)
    assert out.transform == Transform() and s.ctx.assets.size(out.asset) == (W, H)
    assert levels(before, look(s)) <= 1.01


@pytest.mark.parametrize("prop", [{"opacity": 0.4}, {"transform": {"tx": 0.5, "rotation": 0.4, "scale": 0.5}}, {}])
def test_soft_and_see_through_layers_keep_their_look(s, prop):
    props(s, "a", visible=False)
    if prop:
        props(s, "b", **prop)
    before = look(s)
    merge(s, "b", "t")
    assert ids(s) == ["a", "b"] and s.notes == []
    assert levels(before, look(s)) <= 1.51


def test_the_document_background_is_not_baked_in(s):
    s.apply({"op": "set_canvas", "props": {"background": "#ff0000"}})
    props(s, "a", visible=False)
    merge(s, "b", "t")
    assert float(look(s)[..., 3].min()) < 0.9


def test_tiles_leave_no_seams_and_effects_read_across_them(s, monkeypatch):
    s.apply({"op": "add_effect", "id": "b", "kind": "blur", "params": {"radius": 0.05}})
    s.apply({"op": "add_effect", "id": "a", "kind": "twirl"})
    before = look(s)
    monkeypatch.setattr(module, "TILE", 64)
    told = []
    s.on_merge = lambda done, total: told.append((done, total))
    merge(s, "a", "b", "t")
    assert levels(before, look(s)) <= 1.51
    assert told[0] == (1, 20) and told[-1] == (19, 20)


def test_one_layer_merges_into_the_one_below(s):
    before = look(s)
    assert merge(s, "t") == "b"
    assert ids(s) == ["a", "b"] and layer(s, "b").kind == "pixels" and layer(s, "a").kind == "cppn"
    assert layer(s, "b").name == "b"
    assert levels(before, look(s)) <= 1.51


# ---------------------------------------------------------------- where it goes


def test_layers_in_between_end_up_below_the_result(s):
    before = look(s)
    merge(s, "a", "t")
    assert ids(s) == ["b", "a"]
    assert levels(before, look(s)) > 5
    assert s.notes == ["Merged. The picture changed: layers between the merged ones are now below them."]


def test_a_layer_in_between_that_overlaps_nothing_needs_no_note(s):
    s.apply({"op": "add_pixels", "id": "p"})
    s.apply({"op": "paint", "id": "p", "on": "layer", "points": [[0.8, 0.8]], "size": 0.2, "colour": "#00ff00", "opacity": 1.0, "erase": False})
    s.apply({"op": "add_pixels", "id": "q"})
    s.apply({"op": "paint", "id": "q", "on": "layer", "points": [[0.8, -0.8]], "size": 0.2, "colour": "#00ff00", "opacity": 1.0, "erase": False})
    merge(s, "t", "q")
    assert ids(s) == ["a", "b", "p", "t"] and s.notes == []


def test_the_note_says_when_layers_were_blending_with_what_is_below(s):
    props(s, "b", blend="multiply")
    props(s, "t", blend="screen")
    merge(s, "b", "t")
    assert layer(s, "b").blend == "normal"
    assert s.notes == ["Merged. The picture changed: merged layers were blending with layers below them."]


@pytest.mark.parametrize("blend", ["multiply", "screen"])
def test_layers_that_share_a_blend_mode_keep_it_when_that_keeps_the_picture(s, blend):
    props(s, "b", blend=blend, opacity=0.7)
    props(s, "t", blend=blend)
    before = look(s)
    merge(s, "b", "t")
    assert layer(s, "b").blend == blend and s.notes == []
    assert levels(before, look(s)) <= 2.01


def test_the_bottom_layers_blend_mode_serves_when_the_ones_above_stay_inside_it(s):
    """The bottom one covers all of the canvas, so what is over it blends with nothing else."""
    s.apply({"op": "duplicate_layers", "copies": [{"id": "a", "copy": "m", "above": "a"}]})
    s.apply({"op": "set_net", "id": "m", "props": {"coord_scale": 1.0}})
    props(s, "m", blend="multiply")
    props(s, "b", blend="multiply", opacity=0.6)
    props(s, "t", visible=False)
    before = look(s)
    merge(s, "m", "b")
    assert layer(s, "m").blend == "multiply" and s.notes == [] and levels(before, look(s)) <= 2.01


def test_clipped_layers_keep_their_blend_mode_and_their_clip(s):
    s.apply({"op": "duplicate_layers", "copies": [{"id": "b", "copy": "c", "above": "b"}]})
    for i in ("b", "c"):
        props(s, i, clip=True, blend="multiply")
    before = look(s)
    merge(s, "b", "c")
    assert layer(s, "b").clip and layer(s, "b").blend == "multiply" and s.notes == []
    assert levels(before, look(s)) <= 2.01


@pytest.mark.parametrize("size", [(W, H), (1700, 200), (90, 160)])
def test_the_note_is_right_at_the_size_the_app_compares_at(s, monkeypatch, size):
    monkeypatch.setattr(module, "PICTURE_PX", 768)
    s.apply({"op": "set_canvas", "props": {"width_px": size[0], "height_px": size[1]}})
    merge(s, "b", "t")
    assert s.notes == []
    s.undo()
    props(s, "b", blend="multiply")
    props(s, "t", blend="screen")
    merge(s, "b", "t")
    assert s.notes == [f"Merged. The picture changed: {BLENDED}."]


def test_a_blend_mode_that_makes_no_difference_needs_no_note(s):
    props(s, "a", visible=False)  # nothing below to blend with
    props(s, "b", blend="multiply")
    merge(s, "b", "t")
    assert s.notes == []


# ---------------------------------------------------------------- hidden layers and targets


def test_hidden_layers_stay(s):
    props(s, "b", visible=False)
    before = look(s)
    merge(s, "a", "b", "t")
    assert ids(s) == ["b", "a"] and not layer(s, "b").visible and layer(s, "b").kind == "cppn"
    assert levels(before, look(s)) <= 1.01 and s.notes == []


def test_what_is_clipped_to_a_hidden_layer_counts_as_hidden(s):
    props(s, "a", visible=False)
    props(s, "b", clip=True)
    assert showing(s.doc.layers) == {"t": False}
    with pytest.raises(CommandError):
        merge(s, "a", "b", "t")


def test_targets_stay_unless_only_targets_are_merged(s):
    props(s, "b", target=True)
    merge(s, "a", "b", "t")
    assert ids(s) == ["b", "a"] and layer(s, "b").kind == "cppn" and s.notes == []
    s.undo()
    props(s, "t", target=True)
    before = look(s), look(s, target=True)
    merge(s, "b", "t")
    assert ids(s) == ["a", "b"] and layer(s, "b").target and layer(s, "b").kind == "pixels"
    assert levels(before[0], look(s)) == 0 and levels(before[1], look(s, target=True)) <= 1.51


@pytest.mark.parametrize("case", ["bottom", "hidden below", "only hidden", "one shows", "mixed pair", "none", "unknown", "not a list"])
def test_nothing_to_merge_is_refused_and_changes_nothing(s, case):
    which = {"bottom": ["a"], "hidden below": ["t"], "only hidden": ["b", "t"], "one shows": ["b", "t"], "mixed pair": ["t"], "none": [], "unknown": ["a", "x"], "not a list": "ab"}[case]
    if case in ("hidden below", "only hidden", "one shows"):
        props(s, "b", visible=False)
    if case == "only hidden":
        props(s, "t", visible=False)
    if case == "mixed pair":
        props(s, "b", target=True)
    before = doc_to_json(s.doc), len(s._undo)
    with pytest.raises(CommandError):
        s.apply({"op": "merge_layers", "ids": which})
    assert (doc_to_json(s.doc), len(s._undo)) == before


# ---------------------------------------------------------------- clipping


def _clipped(s):
    """a, then text t with b and c clipped to it."""
    s.apply({"op": "move_layer", "id": "t", "index": 1})
    s.apply({"op": "duplicate_layers", "copies": [{"id": "a", "copy": "c", "above": "b"}]})
    props(s, "b", clip=True)
    props(s, "c", clip=True, opacity=0.5)
    s.new_history()


def test_a_base_and_all_that_is_clipped_to_it(s):
    _clipped(s)
    before = look(s)
    merge(s, "t", "b", "c")
    assert ids(s) == ["a", "t"] and not layer(s, "t").clip and s.notes == []
    assert levels(before, look(s)) <= 1.51


def test_a_base_merged_without_what_is_clipped_to_it_keeps_it(s):
    _clipped(s)
    before = look(s)
    merge(s, "t", "b")
    assert ids(s) == ["a", "t", "c"] and layer(s, "c").clip
    # b covers the text's soft edge a little more, and c now shows as far as both do
    assert levels(before, look(s)) < 20 and s.notes == [f"Merged. The picture changed: {READ}."]
    s.undo()
    merge(s, "t", "c")  # b, between them, stays clipped to the result
    assert ids(s) == ["a", "t", "b"] and layer(s, "b").clip


def test_clipped_layers_merged_on_a_soft_base_keep_the_look(s):
    """Clipped to text, two layers cover its soft edges more than one can: the result is cut to its shape instead."""
    _clipped(s)
    props(s, "c", opacity=1.0)
    s.apply({"op": "set_net", "id": "b", "props": {"alpha": False}})
    before = look(s)
    merge(s, "b", "c")
    assert ids(s) == ["a", "t", "b"] and not layer(s, "b").clip and s.notes == []
    assert levels(before, look(s)) <= 1.51


def test_clipped_layers_merged_on_a_hard_base_stay_clipped(s):
    s.apply({"op": "duplicate_layers", "copies": [{"id": "a", "copy": "c", "above": "b"}]})
    props(s, "b", clip=True)
    props(s, "c", clip=True, opacity=0.5)
    before = look(s)
    merge(s, "b", "c")
    assert ids(s) == ["a", "b", "t"] and layer(s, "b").clip and s.notes == []
    assert levels(before, look(s)) <= 1.51


def test_a_clipped_layer_merged_with_one_outside_is_cut_to_its_base(s):
    _clipped(s)
    s.apply({"op": "add_pixels", "id": "p"})
    s.apply({"op": "fill", "id": "p", "on": "layer", "colour": "#00ff0080"})
    before = look(s)
    merge(s, "c", "p")
    assert ids(s) == ["a", "t", "b", "c"] and not layer(s, "c").clip and s.notes == []
    assert levels(before, look(s)) <= 1.51


def test_the_result_never_becomes_the_base_of_other_layers(s):
    _clipped(s)
    merge(s, "a", "b")  # c lies above b, clipped to t
    assert ids(s) == ["t", "c", "a"] and layer(s, "c").clip and not layer(s, "a").clip


# ---------------------------------------------------------------- what read a merged layer


def test_masks_inputs_and_goals_read_the_result(s):
    s.apply({"op": "add_cppn", "id": "r", "seed": 5})
    s.apply({"op": "set_net", "id": "r", "props": {"widths": [8], "z_dim": 4, "image_inputs": [{"asset": "", "layer": "t"}, {"asset": "", "layer": "b"}]}})
    s.apply({"op": "set_mask", "id": "r", "mask": {"layer": "t", "channel": "alpha"}})
    s.apply({"op": "set_train", "id": "r", "props": {"objectives": [{"id": "o", "kind": "image", "source": "layer", "layer": "t"}]}})
    old = s.ctx.nets.get(layer(s, "r")).state_dict()
    merge(s, "b", "t")
    r = layer(s, "r")
    assert r.mask.layer == "b" and [i.layer for i in r.net.image_inputs] == ["b", "b"] and r.train.objectives[0].layer == "b"
    assert all(torch.equal(v, old[k]) for k, v in s.ctx.nets.get(r).state_dict().items())
    assert s.notes and "read a merged layer" in s.notes[0]
    assert torch.isfinite(look(s)).all()
    s.undo()
    assert layer(s, "r").mask.layer == "t"


def test_merged_layers_are_drawn_with_the_masks_they_had(s):
    """b is masked by t, and both are merged; a mask read from a layer that is not merged works too."""
    s.apply({"op": "set_mask", "id": "b", "mask": {"layer": "t", "channel": "alpha", "invert": True}})
    s.apply({"op": "set_mask", "id": "t", "mask": {"layer": "a", "channel": "luma"}})
    before = look(s)
    merge(s, "b", "t")
    assert levels(before, look(s)) <= 1.51


# ---------------------------------------------------------------- visible, stamp


def test_merge_visible_keeps_hidden_layers_and_targets(s):
    s.apply({"op": "add_cppn", "id": "hidden", "seed": 1})
    props(s, "hidden", visible=False)
    s.apply({"op": "add_cppn", "id": "goal", "seed": 2})
    props(s, "goal", target=True)
    props(s, "b", blend="difference")
    before = look(s)
    assert s.apply({"op": "merge_visible"}) == "a"
    assert ids(s) == ["a", "hidden", "goal"] and layer(s, "a").name == "Merged" and s.notes == []
    assert levels(before, look(s)) <= 1.01
    with pytest.raises(CommandError):
        s.apply({"op": "merge_visible"})


def test_stamp_visible_adds_a_layer_on_top(s):
    before = look(s)
    made = s.apply({"op": "stamp_visible"})
    assert ids(s) == ["a", "b", "t", made] and layer(s, made).name == "Stamp" and s.notes == []
    assert levels(before, look(s)) <= 1.01
    assert s.apply({"op": "stamp_visible", "id": "mine"}) == "mine"


def test_a_stamp_of_a_see_through_picture_says_it_shows_twice(s):
    props(s, "a", visible=False)
    s.apply({"op": "stamp_visible"})
    assert s.notes == [STAMPED]


def test_stamp_with_nothing_showing_is_refused(s):
    for i in ids(s):
        props(s, i, visible=False)
    with pytest.raises(CommandError):
        s.apply({"op": "stamp_visible"})


# ---------------------------------------------------------------- undo, training, files


def _kept(s):
    out = {}
    for l in s.doc.layers:
        if isinstance(l, CPPNLayer):
            anchor, training = s.ctx.nets.anchor(l), s.ctx.nets.training(l)
            out[l.id] = [
                {k: v.clone() for k, v in s.ctx.nets.get(l).state_dict().items()},
                anchor and {k: v.clone() for k, v in anchor.items()},
                training and training["step"],
                sorted(s.ctx.nets.marks(l.id)),
            ]
    return out


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(_same, a, b))
    return a == b


def _train(s, i, steps=3):
    s.apply({"op": "set_train", "id": i, "props": {"resolution": 64, "objectives": [{"id": "v", "kind": "image", "source": "vignette"}]}})
    s.train_start(i)
    while s.trainer.step < steps:
        s.train_run(0.01, until_step=steps)


def test_merging_a_network_in_training_ends_the_run_and_undo_brings_all_of_it_back(s):
    _train(s, "b")
    merge(s, "a", "b")
    assert s.trainer.status == "stopped" and [e.label for e in s._undo][-2:] == ["Train layer", "Merge layers"]
    assert s.undo()
    before = _kept(s)
    assert before["b"][1] is not None and before["b"][2] == 3 and before["b"][3] == ["trained"]
    for _ in range(2):
        s.redo()
        assert ids(s) == ["a", "t"] and _kept(s) == {}
        s.undo()
        assert _same(_kept(s), before)


def test_a_run_on_another_layer_goes_on(s):
    _train(s, "a")
    merge(s, "b", "t")
    assert s.trainer.status == "running"
    s.train_run(0.01, until_step=s.trainer.step + 1)
    assert s.trainer.status == "running"
    s.train_stop()


def test_a_merge_that_is_refused_does_not_end_the_run(s):
    _train(s, "a")
    with pytest.raises(CommandError):
        merge(s, "a")
    assert s.trainer.status == "running"
    s.train_stop()


@pytest.mark.parametrize("cmd", [{"op": "remove_layer", "id": "b"}, {"op": "rasterize_layer", "id": "b"}, {"op": "reseed", "id": "b", "seed": 77}])
def test_undo_brings_back_the_original_of_a_network_that_was_replaced(s, cmd):
    s.train_anchor("b")
    before = _kept(s)
    s.apply(cmd)
    s.undo()
    assert _same(_kept(s), before)
    s.redo()
    assert "b" not in s.state()["anchors"]


def test_undo_redo_copy_paste_and_files(s, tmp_path):
    doc, before = doc_to_json(s.doc), look(s)
    merge(s, "b", "t")
    after, picture = doc_to_json(s.doc), look(s)
    assert len(s._undo) == 1 and s.state()["undo"]["undoLabel"] == "Merge layers"
    s.undo()
    assert doc_to_json(s.doc) == doc and levels(before, look(s)) == 0
    s.redo()
    assert doc_to_json(s.doc) == after and levels(picture, look(s)) == 0
    assert s.copy_layers(["b"]) == 1
    pasted = s.apply({"op": "paste_layers"})
    assert layer(s, pasted).kind == "pixels" and layer(s, pasted).asset == layer(s, "b").asset
    s.undo()
    s.save(tmp_path / "m.cppn")
    s.open(tmp_path / "m.cppn")
    assert doc_to_json(s.doc) == after and levels(picture, look(s)) == 0


def test_merging_leaves_no_picture_behind_but_the_result(s):
    known = set(s.ctx.assets.ids())
    merge(s, "b", "t")
    assert set(s.ctx.assets.ids()) - known == {layer(s, "b").asset}


def test_out_of_memory_changes_nothing_and_says_so(s, monkeypatch):
    before = doc_to_json(s.doc)
    monkeypatch.setattr(np, "empty", lambda *a, **k: (_ for _ in ()).throw(MemoryError()))
    with pytest.raises(CommandError):
        merge(s, "a", "b")
    assert doc_to_json(s.doc) == before and s.notes == ["Not merged: this canvas needs more memory than there is."]


@pytest.mark.parametrize("cmd", [{"op": "merge_layers", "ids": ["a", "b"]}, {"op": "merge_visible"}, {"op": "stamp_visible"}])
@pytest.mark.parametrize("small", [True, False], ids=["comparing", "drawing"])
@pytest.mark.parametrize("error", [MemoryError(), torch.OutOfMemoryError("CUDA out of memory"), RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1600000000 bytes."), RuntimeError("CUDA error: out of memory")], ids=["python", "cuda", "cpu", "driver"])
def test_every_way_memory_runs_out_says_so(s, monkeypatch, cmd, small, error):
    """While the look is compared as well as while the result is drawn: the first note is the only one."""
    def fail(*a, **k):
        raise error

    if small:
        monkeypatch.setattr(module.MergeOps, "_keeping", fail)
    else:
        monkeypatch.setattr(module, "iter_tiles", fail)
    props(s, "a", blend="multiply")
    before = doc_to_json(s.doc)
    with pytest.raises(CommandError):
        s.apply(cmd)
    assert doc_to_json(s.doc) == before and s.notes == ["Not merged: this canvas needs more memory than there is."]


def test_other_failures_are_not_called_a_lack_of_memory(s, monkeypatch):
    monkeypatch.setattr(module, "iter_tiles", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        merge(s, "a", "b")
    assert not any("memory" in n for n in s.notes)


def test_a_jump_in_the_history_across_a_merge_brings_all_of_it_back(s):
    from cppn_studio.app.history import StepPictures

    s.train_anchor("b")
    s.apply({"op": "set_weights", "id": "b", "layer": 0, "neuron": 0, "input": 0, "value": 2.5})
    start, before, picture = s.history()[1], _kept(s), look(s)
    merge(s, "b", "t")
    merged = s.history()[1]
    props(s, "b", opacity=0.5)
    s.apply({"op": "stamp_visible"})
    rows, at = s.history()
    assert [(r["label"], r["op"], r["layer"]) for r in rows[-3:]] == [("Merge layers", "merge_layers", "Bloom"), ("Change opacity", "set_layer", "Bloom"), ("Stamp visible", "stamp_visible", "Stamp")]
    pictures = StepPictures(s)
    while pictures.draw_next(lambda: False):
        pass
    assert set(pictures.kept) == {r["id"] for r in rows} and all(data for _, data in pictures.kept.values())
    for _ in range(2):
        assert s.jump(start) and _same(_kept(s), before) and levels(picture, look(s)) == 0
        assert s.jump(at) and "b" not in _kept(s)
    assert s.jump(merged) and ids(s) == ["a", "b"]


# ---------------------------------------------------------------- random documents


def _random(s, rng):
    """Layers of every kind with random looks, clipping, hidden ones and targets."""
    s.apply({"op": "add_pixels", "id": "p"})
    s.apply({"op": "paint", "id": "p", "on": "layer", "points": [[-1, -0.5], [1, 0.6]], "size": 0.7, "colour": "#30a0ff", "opacity": 0.7, "erase": False})
    s.apply({"op": "duplicate_layers", "copies": [{"id": "b", "copy": "b2", "above": "p"}, {"id": "t", "copy": "t2", "above": "b2"}]})
    order = ids(s)
    rng.shuffle(order)
    for i in order:
        s.apply({"op": "move_layer", "id": i, "index": len(order) - 1})
    for n, i in enumerate(ids(s)):
        props(s, i, opacity=rng.choice([1, 1, 0.5]), blend=rng.choice(["normal", "normal", "multiply", "screen", "overlay"]), visible=rng.random() > 0.15, target=rng.random() < 0.1, clip=n > 0 and rng.random() < 0.3)
        if rng.random() < 0.25:
            s.apply({"op": "add_effect", "id": i, "kind": rng.choice(["blur", "drop_shadow", "mirror", "invert"])})


@pytest.mark.parametrize("seed", range(16))
def test_random_documents(s, seed):
    """Merge visible always looks the same; Merge does, or says that it does not; undo is exact."""
    rng = random.Random(seed)
    _random(s, rng)
    start, before = doc_to_json(s.doc), look(s)
    shown = [i for i, target in showing(s.doc.layers).items() if not target]
    if len(shown) > 1:
        s.notes.clear()
        s.apply({"op": "merge_visible"})
        assert levels(before, look(s)) <= 1.51 and s.notes == []
        s.undo()
    for _ in range(4):
        which = rng.sample(ids(s), rng.randint(1, 4))
        s.notes.clear()
        try:
            taken = picked(s.doc.layers, which)
        except ValueError:
            continue
        stay = [i for i in ids(s) if i not in taken]
        assert merge(s, *which) == taken[0]
        assert [i for i in ids(s) if i != taken[0]] == stay or set(ids(s)) == {taken[0], *stay}
        off = (before - look(s)).abs().amax(-1) * 255
        if s.notes:
            assert float(off.max()) > 4, "a note, and nothing changed"
        else:
            assert int((off > 8).sum()) <= 12, "the picture changed, and no note"
        assert s.undo() and doc_to_json(s.doc) == start and levels(before, look(s)) == 0
