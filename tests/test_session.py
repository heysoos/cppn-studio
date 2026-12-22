import copy
import io

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import CommandError, Session, mask_key, render_key
from cppn_studio.composite.compositor import composite_region
from cppn_studio.net.coords import canvas_region
from cppn_studio.project.file import ProjectError


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [32, 16, 8], "z_dim": 4}})
    s.new_history()
    return s


def _png(colour=(200, 30, 30), size=(8, 8), mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, size, colour).save(buf, format="PNG")
    return buf.getvalue()


def _image(session):
    region = canvas_region(session.doc.canvas, 60, 40)
    return composite_region(session.doc, region, session.ctx)


def _first(session):
    return session.doc.layers[0]


def test_default_state_shape(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    state = s.state()
    assert set(state) >= {"doc", "renderKeys", "maskKeys", "undo", "project"}
    assert state["doc"]["canvas"] == {"width_px": 3000, "height_px": 2000, "dpi": 300.0, "background": None}
    assert len(state["doc"]["layers"]) == 1 and state["doc"]["layers"][0]["kind"] == "cppn"
    layer_id = state["doc"]["layers"][0]["id"]
    assert set(state["renderKeys"]) == {layer_id} and state["maskKeys"] == {layer_id: None}
    assert state["undo"] == {"canUndo": False, "canRedo": False, "undoLabel": None, "redoLabel": None}
    assert state["project"] == {"path": None, "name": "Untitled", "dirty": False}


@pytest.mark.parametrize(
    "props",
    [{"opacity": 0.4}, {"blend": "screen"}, {"visible": False}, {"name": "Glow"}, {"adjust": {"hue": 30.0}}],
)
def test_compositor_only_edits_keep_the_render_key(session, props):
    layer_id = _first(session).id
    key = session.state()["renderKeys"][layer_id]
    session.apply({"op": "set_layer", "id": layer_id, "props": props})
    assert session.state()["renderKeys"][layer_id] == key
    for name, value in props.items():
        got = getattr(_first(session), name, None)
        if name == "adjust":  # the old colour command: a Hue / saturation effect
            assert [(e.kind, e.params["hue"]) for e in _first(session).effects] == [("hue_saturation", 30.0)]
        else:
            assert got == value
    assert session.dirty and session.state()["undo"]["canUndo"]


def test_edits_that_change_pixels_change_the_render_key(session):
    layer_id = _first(session).id
    keys = [session.state()["renderKeys"][layer_id]]
    for cmd in (
        {"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0.3}}},
        {"op": "set_z", "id": layer_id, "z": [0.1, 0.2, 0.3, 0.4]},
        {"op": "set_net", "id": layer_id, "props": {"coord_scale": 3.0}},
        {"op": "set_net", "id": layer_id, "props": {"widths": [16, 8]}},
        {"op": "reseed", "id": layer_id, "seed": 99},
    ):
        session.apply(cmd)
        keys.append(session.state()["renderKeys"][layer_id])
    assert len(set(keys)) == len(keys)
    layer = _first(session)
    assert layer.transform.tx == 0.3 and layer.transform.scale == 1.0  # nested props merge
    assert layer.net.seed == 99 and layer.net.widths == [16, 8]


def test_mask_has_its_own_key_and_does_not_touch_the_render_key(session):
    layer_id = _first(session).id
    asset = session.import_asset(_png(), "mask.png")
    assert asset["width"] == 8 and asset["hasAlpha"] is False
    key = session.state()["renderKeys"][layer_id]
    session.apply({"op": "set_mask", "id": layer_id, "mask": {"asset": asset["id"]}})
    state = session.state()
    assert state["renderKeys"][layer_id] == key and state["maskKeys"][layer_id] is not None
    first = state["maskKeys"][layer_id]
    session.apply({"op": "set_mask_props", "id": layer_id, "props": {"invert": True, "transform": {"tx": 0.2}}})
    assert session.state()["maskKeys"][layer_id] != first
    assert _first(session).mask.invert and _first(session).mask.transform.tx == 0.2
    session.apply({"op": "set_mask", "id": layer_id, "mask": None})
    assert session.state()["maskKeys"][layer_id] is None


def test_linked_mask_key_follows_the_layer_transform(session):
    layer = copy.deepcopy(_first(session))
    from cppn_studio.document.model import Mask

    layer.mask = Mask(asset="a")
    unlinked = mask_key(layer)
    layer.transform.tx = 0.5
    assert mask_key(layer) == unlinked
    layer.mask.linked = True
    linked = mask_key(layer)
    layer.transform.tx = 0.6
    assert mask_key(layer) != linked
    assert render_key(layer, 0) != render_key(layer, 1)


@pytest.mark.parametrize(
    "cmd",
    [
        {"op": "set_net", "id": "L", "props": {"widths": []}},
        {"op": "set_net", "id": "L", "props": {"nonsense": 1}},
        {"op": "set_layer", "id": "L", "props": {"transform": {"scale": 0}}},
        {"op": "set_layer", "id": "L", "props": {"blend": "sparkle"}},
        {"op": "set_layer", "id": "L", "props": {"wings": True}},
        {"op": "set_layer", "id": "missing", "props": {"opacity": 0.5}},
        {"op": "set_z", "id": "L", "z": [0.0]},
        {"op": "add_image", "asset": "0000000000000000"},
        {"op": "add_cppn", "preset": "nonsense"},
        {"op": "move_layer", "id": "L", "index": 7},
        {"op": "explode"},
        {"id": "L"},
    ],
)
def test_invalid_commands_change_nothing(session, cmd):
    cmd = {k: (_first(session).id if v == "L" else v) for k, v in cmd.items()}
    before = session.state()
    with pytest.raises(CommandError):
        session.apply(cmd)
    assert session.state() == before


def test_changing_z_dim_resizes_z(session):
    session.apply({"op": "set_net", "id": _first(session).id, "props": {"z_dim": 7}})
    assert len(_first(session).z) == 7 and _first(session).net.z_dim == 7


def test_layer_stack_commands(session):
    base = _first(session).id
    top = session.apply({"op": "add_cppn", "seed": 11, "preset": "tiny"})
    assert [l.id for l in session.doc.layers] == [base, top] and session.doc.layers[1].net.seed == 11
    asset = session.import_asset(_png(), "photo.png")
    image = session.apply({"op": "add_image", "asset": asset["id"]})
    assert session.doc.layers[2].kind == "image" and session.doc.layers[2].id == image
    session.apply({"op": "move_layer", "id": image, "index": 0})
    assert [l.id for l in session.doc.layers] == [image, base, top]
    copy_id = session.apply({"op": "duplicate_layer", "id": base})
    assert [l.id for l in session.doc.layers] == [image, base, copy_id, top]
    assert session.doc.layers[2].name.endswith("copy")
    session.apply({"op": "remove_layer", "id": image})
    assert [l.id for l in session.doc.layers] == [base, copy_id, top]
    assert set(session.state()["renderKeys"]) == {base, copy_id, top}


def test_duplicate_copies_trained_weights(session):
    base = _first(session)
    with torch.no_grad():
        session.ctx.nets.get(base).readout.weight.add_(0.5)
    copy_id = session.apply({"op": "duplicate_layer", "id": base.id})
    dup = session.doc.layers[1]
    a = session.ctx.nets.get(base).state_dict()
    b = session.ctx.nets.get(dup).state_dict()
    assert dup.id == copy_id and all(torch.equal(a[k], b[k]) for k in a)
    assert session.ctx.nets.get(dup) is not session.ctx.nets.get(base)


def test_set_canvas(session):
    session.apply({"op": "set_canvas", "props": {"width_px": 1200, "height_px": 1800, "dpi": 150, "background": "#101010"}})
    c = session.doc.canvas
    assert (c.width_px, c.height_px, c.dpi, c.background) == (1200, 1800, 150, "#101010")
    with pytest.raises(CommandError):
        session.apply({"op": "set_canvas", "props": {"width_px": 0}})


def test_gesture_merges_into_one_undo_step(session):
    layer_id = _first(session).id
    for i in range(5):
        session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0.1 * (i + 1)}}}, gesture="g1")
    session.apply({"op": "set_layer", "id": layer_id, "props": {"opacity": 0.5}}, gesture="g2")
    assert session.undo() and _first(session).opacity == 1.0 and _first(session).transform.tx == pytest.approx(0.5)
    assert session.undo() and _first(session).transform.tx == 0.0
    assert not session.undo()
    assert session.redo() and _first(session).transform.tx == pytest.approx(0.5)
    assert session.state()["undo"]["canRedo"] and session.state()["undo"]["undoLabel"]


def test_a_gesture_that_ends_where_it_started_leaves_no_undo_step(session):
    # a transform cancelled with Esc puts every layer back under the same gesture
    layer_id = _first(session).id
    session.apply({"op": "set_layer", "id": layer_id, "props": {"opacity": 0.5}}, gesture="before")
    session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0.4}}}, gesture="t")
    session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0.0}}}, gesture="t")
    assert session.undo() and _first(session).opacity == 1.0
    assert not session.undo()


def test_a_gesture_put_back_with_whole_numbers_still_leaves_no_undo_step(session):
    # the UI sends 0 where the engine wrote 0.0: the same value, so still nothing to undo
    layer_id = _first(session).id
    session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0.4, "rotation": 0.5}}}, gesture="t")
    session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0, "ty": 0, "rotation": 0, "scale": 1}}}, gesture="t")
    assert not session.undo()


def test_a_new_command_clears_redo(session):
    layer_id = _first(session).id
    session.apply({"op": "set_layer", "id": layer_id, "props": {"opacity": 0.5}})
    session.undo()
    session.apply({"op": "set_layer", "id": layer_id, "props": {"opacity": 0.2}})
    assert not session.redo() and not session.state()["undo"]["canRedo"]


@pytest.mark.parametrize(
    "make_cmd",
    [
        lambda s: {"op": "reseed", "id": s.doc.layers[0].id, "seed": 77},
        lambda s: {"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [16, 8]}},
        lambda s: {"op": "remove_layer", "id": s.doc.layers[0].id},
        lambda s: {"op": "duplicate_layer", "id": s.doc.layers[0].id},
        lambda s: {"op": "set_net", "id": s.doc.layers[0].id, "props": {"output": "rgba"}},
    ],
)
def test_undo_and_redo_restore_the_exact_image_including_trained_weights(session, make_cmd):
    session.apply({"op": "add_cppn", "seed": 5, "preset": "tiny"})
    session.new_history()
    with torch.no_grad():  # weights that no seed can reproduce
        session.ctx.nets.get(session.doc.layers[0]).readout.weight.add_(0.5)
    before = _image(session)
    keys_before = session.state()["renderKeys"]

    session.apply(make_cmd(session))
    after = _image(session)
    keys_after = session.state()["renderKeys"]
    assert session.undo()
    assert (_image(session) - before).abs().max() <= 1e-6
    restored = session.state()["renderKeys"]
    # a layer whose weights were swapped back must get a fresh key so the UI re-renders it
    assert all(restored[k] != keys_after[k] for k in restored if k in keys_after and keys_after[k] != keys_before.get(k))
    assert session.redo()
    assert (_image(session) - after).abs().max() <= 1e-6
    assert session.undo()
    assert (_image(session) - before).abs().max() <= 1e-6


def test_undo_depth_is_capped_at_200(session):
    layer_id = _first(session).id
    for i in range(210):
        session.apply({"op": "set_layer", "id": layer_id, "props": {"opacity": (i % 10) / 10}})
    assert sum(1 for _ in iter(session.undo, False)) == 200


def test_save_and_open_round_trip(session, tmp_path, device):
    asset = session.import_asset(_png(), "photo.png")
    session.apply({"op": "add_image", "asset": asset["id"]})
    session.apply({"op": "set_layer", "id": session.doc.layers[1].id, "props": {"opacity": 0.5}})
    before = _image(session)
    with pytest.raises(CommandError):
        session.save()
    path = session.save(tmp_path / "p.cppn")
    assert path == tmp_path / "p.cppn" and not session.dirty
    assert session.state()["project"] == {"path": str(path), "name": "p.cppn", "dirty": False}

    other = Session(device, tmp_path / "work2", tmp_path / "home2", seed=1)
    other.open(path)
    assert (_image(other) - before).abs().max() <= 1e-6
    assert not other.dirty and not other.state()["undo"]["canUndo"] and other.path == path
    other.apply({"op": "set_layer", "id": other.doc.layers[0].id, "props": {"opacity": 0.5}})
    assert other.save() == path and not other.dirty
    with pytest.raises(ProjectError):
        other.open(tmp_path / "missing.cppn")


def test_new_resets_document_history_and_path(session, tmp_path):
    session.save(tmp_path / "p.cppn")
    session.apply({"op": "set_layer", "id": _first(session).id, "props": {"opacity": 0.5}})
    session.new(1200, 800, 150.0, "#ffffff")
    state = session.state()
    assert state["doc"]["canvas"] == {"width_px": 1200, "height_px": 800, "dpi": 150.0, "background": "#ffffff"}
    assert len(state["doc"]["layers"]) == 1 and state["project"] == {"path": None, "name": "Untitled", "dirty": False}
    assert not state["undo"]["canUndo"]


def test_import_rejects_files_that_are_not_images(session):
    with pytest.raises(CommandError):
        session.import_asset(b"definitely not an image", "notes.png")
    assert session.ctx.assets.ids() == []


def test_autosave_and_recovery(session, tmp_path, device):
    assert session.autosave() is None  # nothing unsaved
    session.apply({"op": "set_layer", "id": _first(session).id, "props": {"opacity": 0.25}})
    before = _image(session)
    recovery = session.autosave()
    assert recovery is not None and recovery.is_file()

    crashed = Session(device, tmp_path / "work2", tmp_path / "home", seed=9)  # same home, as after a crash
    info = crashed.state()["recovery"]
    assert info["name"] == "Untitled" and info["savedAt"]
    crashed.recover(True)
    assert (_image(crashed) - before).abs().max() <= 1e-6
    # kept until the restored work is saved or autosaved again: the restore itself may be what crashes
    assert crashed.dirty and "recovery" not in crashed.state() and recovery.exists()
    crashed.save(tmp_path / "restored.cppn")
    assert not recovery.exists()

    session.apply({"op": "set_layer", "id": _first(session).id, "props": {"opacity": 0.5}})
    session.autosave()
    declined = Session(device, tmp_path / "work3", tmp_path / "home", seed=9)
    declined.recover(False)
    assert "recovery" not in declined.state() and not recovery.exists()


def test_saving_removes_the_recovery_file(session, tmp_path):
    session.apply({"op": "set_layer", "id": _first(session).id, "props": {"opacity": 0.25}})
    recovery = session.autosave()
    session.save(tmp_path / "p.cppn")
    assert not recovery.exists()


def test_a_normal_exit_drops_this_runs_autosave_but_not_an_unanswered_recovery(session, tmp_path, device):
    session.apply({"op": "add_cppn"})
    recovery = session.autosave()
    session.end()
    assert not recovery.exists()

    session.apply({"op": "add_cppn"})
    session.autosave()
    unanswered = Session(device, tmp_path / "work2", session.home)
    unanswered.end()
    assert recovery.exists() and "recovery" in unanswered.state()


def test_a_network_that_cannot_be_built_leaves_the_document_untouched(session, monkeypatch):
    import cppn_studio.net.cppn as cppn_module

    real = cppn_module.build_network

    def build(spec, *args, **kwargs):
        if spec.widths[0] == 999:
            raise RuntimeError("CUDA out of memory")
        return real(spec, *args, **kwargs)

    monkeypatch.setattr(cppn_module, "build_network", build)
    layer = _first(session)
    before_state, before_image = session.state(), _image(session)
    with pytest.raises(CommandError, match="out of memory"):
        session.apply({"op": "set_net", "id": layer.id, "props": {"widths": [999, 3]}})
    assert session.state() == before_state
    assert (_image(session) - before_image).abs().max() <= 1e-6
    session.apply({"op": "set_net", "id": layer.id, "props": {"widths": [16, 3]}})  # still editable
    session.undo()
    assert (_image(session) - before_image).abs().max() <= 1e-6


@pytest.mark.parametrize("props", [{"widths": [100000, 3]}, {"widths": [8] * 100}, {"z_dim": 100000}, {"fourier_dim": 100000}])
def test_absurd_network_sizes_are_refused(session, props):
    before = session.state()
    with pytest.raises(CommandError):
        session.apply({"op": "set_net", "id": _first(session).id, "props": props})
    assert session.state() == before


# ---- copies of layers: duplicate, and copy and paste ----


def _trained(session, layer):
    """Give the layer an original and weights that no seed reproduces, as a training run would."""
    session.train_anchor(layer.id)
    with torch.no_grad():
        session.ctx.nets.get(layer).readout.weight.add_(0.5)
    objectives = [{"id": "an", "kind": "anchor", "weight": 3}, {"id": "st", "kind": "spectral", "source": "original"}]
    session.apply({"op": "set_train", "id": layer.id, "props": {"lr": 0.004, "objectives": objectives}})
    return _first(session)


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def test_a_duplicate_keeps_the_original_and_the_training_settings(session):
    base = _trained(session, _first(session))
    copy_id = session.apply({"op": "duplicate_layer", "id": base.id})
    dup = session.doc.layers[1]
    nets = session.ctx.nets
    assert nets.anchor(dup) is not None and _same(nets.anchor(dup), nets.anchor(base))
    assert not _same(nets.anchor(dup), nets.state(dup.id))  # the original, not the trained weights
    assert copy_id in session.state()["anchors"]
    assert dup.train == base.train and dup.train is not base.train


def test_a_copied_layer_is_pasted_as_it_was_when_copied(session):
    base = _trained(session, _first(session))
    top = session.apply({"op": "add_cppn", "seed": 9, "preset": "tiny"})
    weights = {k: v.clone() for k, v in session.ctx.nets.state(base.id).items()}
    original = session.ctx.nets.anchor(base)
    assert session.copy_layers([base.id]) == 1
    session.apply({"op": "reseed", "id": base.id, "seed": 77})  # the source changes after the copy...
    session.undo()  # ...and things are undone: neither touches what was copied
    session.apply({"op": "remove_layer", "id": base.id})

    pasted = session.apply({"op": "paste_layers", "above": top})
    layer = session.doc.layers[-1]
    assert layer.id == pasted and layer.id not in (base.id, top) and layer.name == f"{base.name} copy"
    assert _same(session.ctx.nets.state(pasted), weights)
    assert _same(session.ctx.nets.anchor(layer), original)
    assert layer.train == base.train and layer.z == base.z and layer.net == base.net

    again = session.apply({"op": "paste_layers"})  # nothing to go above: on top, and a layer of its own
    assert again not in (pasted, base.id) and session.doc.layers[-1].id == again
    assert session.ctx.nets.get(session.doc.layers[-1]) is not session.ctx.nets.get(layer)


def test_pasting_is_one_undo_step_and_keeps_the_order_of_several_layers(session):
    base = _trained(session, _first(session))
    second = session.apply({"op": "add_cppn", "seed": 9, "preset": "tiny"})
    assert session.copy_layers([second, base.id]) == 2  # whatever order they were picked in
    before = _image(session)
    session.apply({"op": "paste_layers", "above": base.id})
    names = [l.name for l in session.doc.layers]
    assert names == [base.name, f"{base.name} copy", f"{session.doc.layers[-1].name} copy", session.doc.layers[-1].name]
    pasted = _image(session)
    session.undo()
    assert len(session.doc.layers) == 2 and torch.equal(_image(session), before)
    session.redo()
    assert torch.equal(_image(session), pasted)
    assert session.ctx.nets.anchor(session.doc.layers[1]) is not None  # the original comes back with it


def test_pasting_with_nothing_copied_says_so(session):
    with pytest.raises(CommandError, match="copy a layer first"):
        session.apply({"op": "paste_layers"})
    assert session.copy_layers(["no-such-layer"]) == 0
    with pytest.raises(CommandError, match="copy a layer first"):
        session.apply({"op": "paste_layers"})
    assert len(session.doc.layers) == 1 and not session.state()["undo"]["canUndo"]


def test_a_copied_image_layer_can_be_pasted_into_another_project(session, tmp_path):
    asset = session.import_asset(_png(), "photo.png")
    image = session.apply({"op": "add_image", "asset": asset["id"]})
    mask = session.import_asset(_png((90, 90, 90)), "mask.png")
    session.apply({"op": "set_mask", "id": image, "mask": {"asset": mask["id"]}})
    session.copy_layers([image])
    session.new(300, 200, 72)
    session.save(tmp_path / "other.cppn")
    session.open(tmp_path / "other.cppn")  # a project with none of those images
    pasted = session.apply({"op": "paste_layers"})
    layer = session.doc.layers[-1]
    assert (layer.id, layer.asset, layer.mask.asset) == (pasted, asset["id"], mask["id"])
    assert float(_image(session)[..., 3].max()) > 0  # and it draws


# ---- a copy dragged off its layer (Alt-drag): the copy and its moves are one gesture ----


def test_a_named_copy_moved_in_the_same_gesture_is_one_undo_step(session):
    base = _first(session)
    top = session.apply({"op": "add_cppn"})
    with torch.no_grad():
        session.ctx.nets.get(base).readout.weight.add_(0.5)
    steps = len(session._undo)
    assert session.apply({"op": "duplicate_layer", "id": base.id, "copy": "c1", "above": top}, "g") == "c1"
    for x in (0.1, 0.2):
        session.apply({"op": "set_layer", "id": "c1", "props": {"transform": {"tx": x}}}, "g")
    assert [l.id for l in session.doc.layers] == [base.id, top, "c1"]
    assert len(session._undo) == steps + 1 and session._undo[-1].label == "Duplicate layer"
    session.undo()
    assert [l.id for l in session.doc.layers] == [base.id, top]
    session.redo()
    moved = session.find_layer("c1")
    assert moved.transform.tx == 0.2
    assert torch.equal(session.ctx.nets.get(moved).readout.weight, session.ctx.nets.get(session.find_layer(base.id)).readout.weight)


def test_a_copy_taken_back_in_its_own_gesture_leaves_no_undo_step(session):
    base = _first(session)
    session.apply({"op": "set_layer", "id": base.id, "props": {"opacity": 0.5}})
    steps = len(session._undo)
    session.apply({"op": "duplicate_layer", "id": base.id, "copy": "c1"}, "g")
    session.apply({"op": "set_layer", "id": "c1", "props": {"transform": {"tx": 0.1}}}, "g")
    session.apply({"op": "remove_layer", "id": "c1"}, "g")
    assert len(session._undo) == steps
    session.undo()  # the step before it
    assert session.doc.layers[0].opacity == 1.0


def test_a_layer_made_and_removed_in_a_gesture_that_did_more_undoes_and_redoes(session):
    base = _first(session)
    session.apply({"op": "duplicate_layer", "id": base.id, "copy": "c1"}, "g")
    session.apply({"op": "set_layer", "id": base.id, "props": {"opacity": 0.5}}, "g")
    session.apply({"op": "remove_layer", "id": "c1"}, "g")
    session.undo()
    assert [(l.id, l.opacity) for l in session.doc.layers] == [(base.id, 1.0)]
    session.redo()
    assert [(l.id, l.opacity) for l in session.doc.layers] == [(base.id, 0.5)]


def test_a_copy_needs_a_name_of_its_own(session):
    base = _first(session)
    with pytest.raises(CommandError, match="already used"):
        session.apply({"op": "duplicate_layer", "id": base.id, "copy": base.id})


# ---- layers copied together keep to each other ----


def _reading_each_other(session):
    """b is masked by a, reads a's picture and trains toward a; c is masked by a too."""
    a = _first(session).id
    b, c = session.apply({"op": "add_cppn"}), session.apply({"op": "add_cppn"})
    session.apply({"op": "set_net", "id": b, "props": {"image_inputs": [{"asset": "", "layer": a}]}})
    session.apply({"op": "set_train", "id": b, "props": {"objectives": [{"id": "o", "kind": "image", "source": "layer", "layer": a}]}})
    for i in (b, c):
        session.apply({"op": "set_mask", "id": i, "mask": {"layer": a, "channel": "luma"}})
    return a, b, c


def _reads(session, layer_id):
    layer = session.find_layer(layer_id)
    return [layer.mask.layer, layer.net.image_inputs[0].layer, layer.train.objectives[0].layer]


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
def test_layers_duplicated_together_read_each_others_copies(session, order):
    a, b, c = _reading_each_other(session)
    with torch.no_grad():
        session.ctx.nets.get(session.find_layer(b)).readout.weight.add_(0.5)
    ids = {"a": a, "b": b}
    steps = len(session._undo)
    session.apply({"op": "duplicate_layers", "copies": [{"id": ids[k], "copy": f"{k}2"} for k in order]})
    assert _reads(session, "b2") == ["a2"] * 3
    assert _reads(session, b) == [a] * 3 and session.find_layer(c).mask.layer == a
    assert len(session._undo) == steps + 1 and session._undo[-1].label == "Duplicate layers"
    nets = [session.ctx.nets.get(session.find_layer(i)).state_dict() for i in (b, "b2")]
    assert all(torch.equal(nets[0][k], nets[1][k]) for k in nets[0])


def test_a_layer_duplicated_alone_goes_on_reading_what_it_read(session):
    a, b, _ = _reading_each_other(session)
    assert _reads(session, session.apply({"op": "duplicate_layer", "id": b})) == [a] * 3


def test_layers_pasted_together_read_each_others_copies(session):
    a, b, c = _reading_each_other(session)
    session.copy_layers([a, b])
    b2 = session.apply({"op": "paste_layers"})
    a2 = session.doc.layers[-2].id
    assert a2 not in (a, b, c) and _reads(session, b2) == [a2] * 3
    session.copy_layers([b])
    assert _reads(session, session.apply({"op": "paste_layers"})) == [a] * 3


@pytest.mark.parametrize("how", ["duplicate", "paste"])
def test_a_copy_of_the_bottom_layer_is_never_clipped_to_it(session, how):
    base = _first(session)
    top = session.apply({"op": "add_cppn"})
    session.apply({"op": "set_layer", "id": top, "props": {"clip": True}})
    session.apply({"op": "remove_layer", "id": base.id})  # the clip flag is left on the bottom layer
    if how == "duplicate":
        made = session.apply({"op": "duplicate_layer", "id": top})
    else:
        session.copy_layers([top])
        made = session.apply({"op": "paste_layers"})
    assert not session.find_layer(made).clip


def test_a_gesture_that_leaves_no_step_leaves_what_could_be_redone(session):
    base = _first(session)
    session.apply({"op": "set_layer", "id": base.id, "props": {"opacity": 0.5}})
    session.undo()
    move = lambda x, g: session.apply({"op": "set_layer", "id": base.id, "props": {"transform": {"tx": x}}}, g)
    for x in (0.1, 0.0, 0.2, 0.0):  # through where it began and out again
        move(x, "g")
    session.apply({"op": "duplicate_layer", "id": base.id, "copy": "c1"}, "h")
    session.apply({"op": "remove_layer", "id": "c1"}, "h")
    assert session.state()["undo"]["canRedo"]
    session.redo()
    assert session.doc.layers[0].opacity == 0.5
    session.undo()
    move(0.1, "i")  # a real edit still clears it
    assert not session.state()["undo"]["canRedo"]


def _with_redo(session, kind, params=None):
    """A layer with an effect, a step before it to undo, and one that can be redone; and the effect's setter."""
    base = _first(session)
    session.apply({"op": "set_layer", "id": base.id, "props": {"opacity": 0.8}})
    fx = session.apply({"op": "add_effect", "id": base.id, "kind": kind, "params": params or {}})
    session.apply({"op": "set_layer", "id": base.id, "props": {"opacity": 0.5}})
    session.undo()
    return fx, lambda values, g: session.apply({"op": "set_effect", "id": base.id, "effect": fx, "props": {"params": values}}, g)


@pytest.mark.parametrize(
    ("kind", "on_the_way", "default"),
    [
        ("colour_to_alpha", {"colour": "#123456"}, {"colour": "#ffffff"}),  # a colour picked and cancelled
        ("colour_to_alpha", {"range": 0.7}, None),  # a slider dragged back to where it stood
        ("mirror", {"centre": [0.3, 0.2]}, None),  # a point: a tuple in the spec, a list in the document
    ],
)
def test_an_effect_setting_never_set_and_back_at_its_default_leaves_no_step(session, kind, on_the_way, default):
    from cppn_studio.effects import registry

    fx, put = _with_redo(session, kind)
    spec = registry.effects()[kind].SPEC
    if default is None:
        default = {p.name: list(p.default) if isinstance(p.default, tuple) else p.default for p in spec.params if p.name in on_the_way}
    assert default and default != on_the_way
    before = session.state()["undo"]
    put(on_the_way, "g")
    assert not session.state()["undo"]["canRedo"]
    put(default, "g")
    assert session.state()["undo"] == before and before["canRedo"]
    assert session.doc.layers[0].effects[0].params == default  # what was sent is stored as ever
    session.redo()
    assert session.doc.layers[0].opacity == 0.5
    session.undo()
    session.undo()
    assert session.doc.layers[0].effects == []
    session.undo()
    assert session.doc.layers[0].opacity == 1
    session.redo()
    session.redo()
    assert [e.id for e in session.doc.layers[0].effects] == [fx]


def test_an_effect_gesture_that_changes_something_keeps_its_step(session):
    base = _first(session)
    fx, put = _with_redo(session, "colour_to_alpha")
    for colour in ("#111111", "#ffffff", "#222222"):  # by way of the default
        put({"colour": colour}, "g")
    assert not session.state()["undo"]["canRedo"]
    session.undo()
    assert session.doc.layers[0].effects[0].params.get("colour", "#ffffff") == "#ffffff"
    # away from a value that was set, to the default: a change
    put({"colour": "#333333"}, "h")
    put({"colour": "#ffffff"}, "i")
    session.undo()
    assert session.doc.layers[0].effects[0].params == {"colour": "#333333"}
    # an effect added and left at its defaults in one gesture is still a step
    made = session.apply({"op": "add_effect", "id": base.id, "kind": "colour_to_alpha"}, "j")
    session.apply({"op": "set_effect", "id": base.id, "effect": made, "props": {"params": {"colour": "#ffffff"}}}, "j")
    session.undo()
    assert [e.id for e in session.doc.layers[0].effects] == [fx]


def test_settings_of_an_effect_not_known_here_compare_as_they_are():
    from cppn_studio.app.session import _same_picture

    doc = lambda kind, params: {"canvas": {}, "layers": [{"id": "a", "effects": [{"id": "e", "kind": kind, "enabled": True, "params": params}]}]}
    assert not _same_picture(doc("from_later", {}), doc("from_later", {"colour": "#ffffff"}))
    assert not _same_picture(doc("colour_to_alpha", {}), doc("colour_to_alpha", {"from_later": 1}))
    assert _same_picture(doc("colour_to_alpha", {}), doc("colour_to_alpha", {"colour": "#ffffff"}))
    assert not _same_picture(doc("colour_to_alpha", {}), {**doc("colour_to_alpha", {}), "canvas": {"dpi": 1}})
