"""Groups of layers: the order, how they are drawn, and every command on them."""

import copy
import dataclasses
import json
import random
from pathlib import Path

import pytest
import torch

from cppn_studio.app import groups as ops
from cppn_studio.app import merge as merging
from cppn_studio.app.groups import UNGROUPED
from cppn_studio.app.merge import BLENDED
from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region, layer_rgba
from cppn_studio.document.groups import MAX_NESTING, Order, check, clip_units, in_target, is_group, mask_extent, moved_with, placed
from cppn_studio.document.model import PASS_THROUGH, CPPNLayer, GroupLayer, ImageLayer, Mask, Transform
from cppn_studio.document.serialize import NEWEST_SCHEMA, DocumentError, ProjectVersionError, doc_from_json, doc_to_json, validate
from cppn_studio.effects.registry import effects
from cppn_studio.net.coords import canvas_region
from cppn_studio.paint import brush

W, H = 60, 40


@pytest.fixture
def s(device, tmp_path, monkeypatch):
    """Five small layers, bottom first: "a" a network over the canvas, "b" a see-through one, "p" and "q" pixels, "t" text."""
    monkeypatch.setattr(brush, "PAINT_LONG_SIDE", 2 * W)  # not 2048: making and reading those rasters took nearly all the time
    monkeypatch.setattr(ops, "PICTURE_PX", W)
    monkeypatch.setattr(merging, "PICTURE_PX", W)
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": W, "height_px": H}})
    first = s.doc.layers[0].id
    for n, i in enumerate(("a", "b")):
        s.apply({"op": "add_cppn", "id": i, "seed": 3 + n})
        s.apply({"op": "set_net", "id": i, "props": {"widths": [8], "z_dim": 4, "alpha": i == "b"}})
    s.apply({"op": "remove_layer", "id": first})
    for i, colour, y in (("p", "#ff4020", -0.3), ("q", "#20a0ff", 0.3)):
        s.apply({"op": "add_pixels", "id": i})
        s.apply({"op": "paint", "id": i, "on": "layer", "points": [[-0.8, y], [0.8, y]], "size": 1.0, "feather": 0.4, "colour": colour, "opacity": 0.8, "erase": False})
    s.apply({"op": "add_text", "id": "t", "props": {"text": "Bloom", "size": 4, "color": "#ffee00"}, "transform": {"tx": -0.9}})
    for i in "abpqt":
        props(s, i, name=i)
    s.new_history()
    return s


def props(s, i, **kw):
    s.apply({"op": "set_layer", "id": i, "props": kw})


def group(s, *ids, id="g", **kw):
    s.apply({"op": "group", "ids": list(ids), "id": id})
    if kw:
        props(s, id, **kw)


def raw(s, target=False, doc=None, **kw):
    with torch.no_grad():
        return composite_region(doc or s.doc, canvas_region(s.doc.canvas), s.ctx, target=target, **kw)


def flat(rgba):
    return torch.cat([rgba[..., :3] * rgba[..., 3:], rgba[..., 3:]], dim=-1)


def look(s, target=False, **kw):
    return flat(raw(s, target, **kw))


def alone(s, i, opacity=True):
    with torch.no_grad():
        return layer_rgba(layer(s, i), s.doc.canvas, canvas_region(s.doc.canvas), s.ctx, bake_opacity=opacity)


def levels(a, b):
    return float((a - b).abs().max()) * 255


def ids(s):
    return [l.id for l in s.doc.layers]


def layer(s, i):
    return next(l for l in s.doc.layers if l.id == i)


def tree(s, inside=""):
    """The order as nested lists: a group is [its id, what it holds, bottom first]."""
    return [[l.id, *tree(s, l.id)] if is_group(l) else l.id for l in s.doc.layers if l.group == inside]


# ------------------------------------------------------------- the document


def _doc(s, **groups):
    """The session's document with layers put in groups by hand: {layer id: group id}, as given."""
    data = json.loads(doc_to_json(s.doc))
    for l in data["layers"]:
        if l["id"] in groups:
            l["group"] = groups[l["id"]]
    return data


def test_a_group_lies_right_above_what_it_holds(s):
    group(s, "b", "p")
    assert ids(s) == ["a", "b", "p", "g", "q", "t"] and tree(s) == ["a", ["g", "b", "p"], "q", "t"]
    g = layer(s, "g")
    assert (g.kind, g.name, g.blend, g.opacity, g.folded, g.transform) == ("group", "Group 1", PASS_THROUGH, 1.0, False, Transform())


@pytest.mark.parametrize("wrong", [{"a": "g"}, {"q": "g"}, {"q": "x"}, {"q": "a"}, {"p": ""}, {"g": "g"}, {"b": ""}])
def test_a_broken_order_is_refused(s, wrong):
    group(s, "b", "p", "q")
    s.apply({"op": "move_layers", "ids": ["a"], "above": "g"})
    s.apply({"op": "move_layers", "ids": ["q"], "above": "a"})
    data = _doc(s, **wrong)
    doc = doc_from_json(json.dumps(data))
    if wrong in ({"b": ""},):  # taking out the lowest leaves a whole run
        validate(doc)
        return
    with pytest.raises(DocumentError):
        validate(doc)


def test_files(s, tmp_path):
    text = doc_to_json(s.doc)
    assert '"schema": 9' in text and '"group"' not in text  # 0.3.1 opens what has no groups
    group(s, "b", "p", opacity=0.5)
    s.apply({"op": "add_effect", "id": "g", "kind": "blur"})
    s.apply({"op": "fold_group", "id": "g", "folded": True})
    text, before = doc_to_json(s.doc), look(s)
    data = json.loads(text)
    assert data["schema"] == 12 and [l.get("group") for l in data["layers"]] == [None, "g", "g", None, None, None]
    assert doc_from_json(text) == s.doc
    with pytest.raises(ProjectVersionError):
        doc_from_json(text.replace('"schema": 12', f'"schema": {NEWEST_SCHEMA + 1}'))
    s.save(tmp_path / "g.cppn")
    s.open(tmp_path / "g.cppn")
    assert doc_to_json(s.doc) == text and layer(s, "g").folded and levels(before, look(s)) == 0


def test_groups_nest_to_a_limit(s):
    group(s, "b", id="g1")
    for n in range(2, MAX_NESTING + 1):
        group(s, f"g{n - 1}", id=f"g{n}")
    before = doc_to_json(s.doc)
    with pytest.raises(CommandError, match="nest"):
        group(s, "g10", id="g11")
    assert doc_to_json(s.doc) == before
    assert s.apply({"op": "remove_layer", "id": "g10"}) is None and ids(s) == ["a", "p", "q", "t"]


@pytest.mark.parametrize("blend", ["pass_through", "nonsense"])
def test_only_a_group_passes_through(s, blend):
    with pytest.raises(CommandError):
        props(s, "a", blend=blend)


# ------------------------------------------------------------------ drawing


def _random_looks(s, rng, clips=True):
    order = ids(s)
    rng.shuffle(order)
    for i in order:
        s.apply({"op": "move_layer", "id": i, "index": len(order) - 1})
    for n, i in enumerate(ids(s)):
        props(s, i, opacity=rng.choice([1, 1, 0.5]), blend=rng.choice(["normal", "normal", "multiply", "screen", "overlay", "difference"]), visible=rng.random() > 0.15, target=rng.random() < 0.15, clip=clips and n > 0 and rng.random() < 0.3)
        if rng.random() < 0.25:
            s.apply({"op": "add_effect", "id": i, "kind": rng.choice(["blur", "drop_shadow", "mirror", "invert"])})
        if rng.random() < 0.2:
            other = rng.choice([o for o in ids(s) if o != i])
            try:
                s.apply({"op": "set_mask", "id": i, "mask": {"layer": other, "channel": "alpha"}})
            except CommandError:
                pass  # a loop


@pytest.mark.parametrize("seed", range(25))
def test_grouping_a_run_changes_no_bit_of_the_picture(s, seed):
    """Pass through, 100%, no mask: any run of layers (with what is clipped to them), and runs of groups."""
    rng = random.Random(seed)
    _random_looks(s, rng)
    before = raw(s), raw(s, target=True)
    for n in range(3):
        parent = rng.choice(["", *(l.id for l in s.doc.layers if is_group(l))])
        units = list(clip_units(Order(s.doc.layers).kids[parent]))
        i = rng.randrange(len(units))
        run = units[i : rng.randint(i + 1, len(units))]
        group(s, *(l.id for base, clipped in run for l in (base, *clipped)), id=f"g{n}")
        assert torch.equal(before[0], raw(s)) and torch.equal(before[1], raw(s, target=True))
    for n in range(3):
        s.notes.clear()
        s.apply({"op": "ungroup", "id": f"g{n}"})
        assert torch.equal(before[0], raw(s)) and torch.equal(before[1], raw(s, target=True)) and s.notes == []


def test_pass_through_with_an_opacity_and_a_mask_mixes_with_what_was_there(s):
    props(s, "p", blend="multiply")
    props(s, "a", opacity=0.7)
    below = look(s, only={"a"})
    group(s, "b", "p")
    props(s, "q", visible=False)
    props(s, "t", visible=False)
    after = look(s)
    props(s, "g", opacity=0.3)
    assert levels(look(s), below + (after - below) * 0.3) < 0.01
    s.apply({"op": "set_mask", "id": "g", "mask": {"layer": "q", "channel": "alpha", "invert": True}})
    cut = 1 - alone(s, "q")[..., 3:]
    assert levels(look(s), below + (after - below) * 0.3 * cut) < 0.01
    props(s, "g", opacity=0)
    assert levels(look(s), below) == 0


def _as_one_layer(s, i):
    """The document with a group replaced by a layer of pixels holding what it holds, everything else the same."""
    g = layer(s, i)
    twin = copy.deepcopy(s.doc)
    with torch.no_grad():
        content = composite_region(s.doc, canvas_region(s.doc.canvas), s.ctx, within=i)
    asset = s.ctx.assets.add_array((content.clamp(0, 1) * 65535).round().cpu().numpy().astype("uint16"))
    order = Order(twin.layers)
    inside = {l.id for l in order.flat(i)}
    from cppn_studio.document.model import ImageLayer

    flat_ = ImageLayer(id=i, name="one", asset=asset, kind="pixels", blend="normal" if g.blend == PASS_THROUGH else g.blend, opacity=g.opacity, mask=g.mask, clip=g.clip, effects=g.effects, transform=g.transform, visible=g.visible, group=g.group)
    twin.layers = [flat_ if l.id == i else l for l in twin.layers if l.id not in inside]
    return twin


@pytest.mark.parametrize("blend", ["normal", "overlay", "difference", "color"])
@pytest.mark.parametrize("more", ["plain", "effects", "clipped", "clips", "nested"])
def test_any_other_group_is_one_picture(s, blend, more):
    """On a blend mode, with effects, clipped or clipped to: as a layer of pixels that holds the same."""
    props(s, "p", blend="multiply")
    group(s, "b", "p", "q", blend=blend, opacity=0.8)
    s.apply({"op": "set_mask", "id": "g", "mask": {"layer": "a", "channel": "luma"}})
    if more == "effects":
        s.apply({"op": "add_effect", "id": "g", "kind": "drop_shadow"})
        s.apply({"op": "add_effect", "id": "g", "kind": "twirl"})
    if more == "clipped":
        s.apply({"op": "move_layers", "ids": ["t"], "below": "g"})
        props(s, "g", clip=True)
    if more == "clips":
        props(s, "t", clip=True, blend="screen")
    if more == "nested":
        group(s, "g", "t", id="outer", blend="normal", opacity=0.6)
    assert levels(look(s), look(s, doc=_as_one_layer(s, "g"))) < 0.1


@pytest.mark.parametrize("why", ["effects", "clips to", "clipped to"])
def test_what_needs_one_picture_makes_a_pass_through_group_one(s, why):
    props(s, "p", blend="multiply")
    group(s, "b", "p")
    if why == "effects":
        s.apply({"op": "add_effect", "id": "g", "kind": "blur"})
    if why == "clips to":
        props(s, "g", clip=True)
    if why == "clipped to":
        props(s, "q", clip=True)
    mode = look(s)
    props(s, "g", blend="normal")
    assert levels(mode, look(s)) == 0


def test_effects_that_are_off_leave_it_passing_through(s):
    props(s, "p", blend="multiply")
    before = raw(s)
    group(s, "p", "q")
    s.apply({"op": "add_effect", "id": "g", "kind": "blur"})
    assert not torch.equal(before, raw(s))
    props(s, "g", effects_on=False)
    assert torch.equal(before, raw(s))


def test_a_clip_stays_in_its_group(s):
    group(s, "p", "q")
    s.doc = doc_from_json(doc_to_json(s.doc))
    before = raw(s)
    with pytest.raises(CommandError, match="no layer below"):
        props(s, "p", clip=True)
    layer(s, "p").clip = True  # a flag left on the bottom one means nothing
    assert torch.equal(before, raw(s))


def test_hidden_groups_and_members(s):
    without = look(s, only={"a", "q", "t"})
    group(s, "b", "p", blend="normal")
    props(s, "g", visible=False)
    assert levels(without, look(s)) == 0
    props(s, "g", visible=True)
    props(s, "b", visible=False)
    props(s, "p", visible=False)
    assert levels(without, look(s)) < 0.01
    s.apply({"op": "add_effect", "id": "g", "kind": "invert"})
    assert levels(without, look(s)) < 0.01  # an empty picture stays empty


def test_an_empty_group_shows_nothing(s):
    before = raw(s)
    s.apply({"op": "group", "ids": [], "id": "e", "above": "b"})
    assert ids(s) == ["a", "b", "e", "p", "q", "t"] and torch.equal(before, raw(s))
    props(s, "e", blend="overlay")
    assert torch.equal(before, raw(s))
    assert float(alone(s, "e").abs().max()) == 0


def test_only_some_of_a_group(s):
    """Solo on a member shows it with the group's look; on a group, all it holds."""
    group(s, "p", "q", blend="normal", opacity=0.5)
    s.apply({"op": "add_effect", "id": "g", "kind": "invert"})
    whole, one = look(s, only={"g"}), look(s, only={"p"})
    props(s, "a", visible=False)
    props(s, "b", visible=False)
    props(s, "t", visible=False)
    assert levels(whole, look(s)) < 0.01
    props(s, "q", visible=False)
    assert levels(one, look(s)) < 0.01


def test_what_is_clipped_to_a_group_keeps_its_shape_when_shown_alone(s):
    group(s, "p", "q")
    props(s, "t", clip=True)
    shape = alone(s, "g")[..., 3:]
    assert levels(look(s, only={"t"}), flat(alone(s, "t")) * shape) < 0.01


def test_tiles_leave_no_seams(s, tmp_path):
    """Export in small tiles, with a group whose effect reads far and one that reads near."""
    from PIL import Image
    import numpy as np

    from cppn_studio.export.export import export_document
    from cppn_studio.export.options import ExportOptions

    group(s, "b", "p", blend="normal")
    s.apply({"op": "add_effect", "id": "g", "kind": "drop_shadow"})
    group(s, "q", "t", id="h")
    s.apply({"op": "add_effect", "id": "h", "kind": "mirror"})
    props(s, "a", visible=False)
    export_document(s.doc, s.ctx, tmp_path / "x.png", ExportOptions(W, H, 72, "png8", 1, True, 16))
    got = torch.from_numpy(np.asarray(Image.open(tmp_path / "x.png")).astype("float32") / 255)
    assert levels(flat(got), look(s).cpu()) <= 1.01


# ------------------------------------------------------------------ targets


def test_a_target_group_takes_its_layers_out_of_the_picture(s):
    props(s, "p", blend="multiply")
    group(s, "p", "q", opacity=0.6)
    without = look(s, only={"a", "b", "t"})
    props(s, "g", target=True)
    assert levels(without, look(s)) == 0
    aim = look(s, target=True)
    assert levels(aim, flat(alone(s, "g"))) < 0.01
    props(s, "p", target=True)  # a mark inside a marked group changes nothing
    assert levels(aim, look(s, target=True)) == 0 and levels(without, look(s)) == 0


def test_a_target_in_a_group_that_is_not_one(s):
    group(s, "p", "q", blend="normal", opacity=0.5)
    props(s, "p", target=True)
    assert levels(look(s, target=True), flat(alone(s, "p")) * 0.5) < 0.01
    props(s, "t", clip=True)
    aim, picture = look(s, target=True), look(s)
    assert levels(aim, flat(alone(s, "p")) * 0.5) < 0.01  # what is clipped to the group stays with it
    assert levels(alone(s, "g")[..., 3:], alone(s, "q")[..., 3:] * 0.5) < 0.01
    props(s, "p", visible=False)
    assert levels(picture, look(s)) < 0.01


def test_training_a_target_is_refused_in_a_target_group_too(s):
    s.apply({"op": "set_train", "id": "b", "props": {"objectives": [{"id": "o", "kind": "image", "source": "vignette"}]}})
    group(s, "b", "p")
    props(s, "g", target=True)
    with pytest.raises(CommandError, match="part of the target"):
        s.train_start("b")


# ------------------------------------------------- masks, image inputs and goals


def _train(s, i, steps=2, **goal):
    s.apply({"op": "set_train", "id": i, "props": {"resolution": 64, "sampling": "grid", "objectives": [{"id": "o", "kind": "image", "source": "vignette", **goal}]}})
    s.train_start(i)
    _step(s, steps)


def _step(s, steps=1):
    until = s.trainer.step + steps
    while s.trainer.step < until and s.trainer.status == "running":
        s.train_run(0.01, until_step=until)


def test_a_group_as_a_mask_and_an_image_input(s):
    group(s, "p", "q", opacity=0.5)
    s.apply({"op": "set_mask", "id": "a", "mask": {"layer": "g", "channel": "alpha"}})
    shape = alone(s, "g", opacity=False)[..., 3]
    assert levels(alone(s, "a")[..., 3], shape) < 0.01
    s.apply({"op": "set_net", "id": "b", "props": {"image_inputs": [{"asset": "", "layer": "g", "channels": "rgba"}]}})
    before, keys = alone(s, "b"), s.state()
    props(s, "q", visible=False)
    after = s.state()
    assert levels(before, alone(s, "b")) > 1
    for i, kind in (("a", "maskKeys"), ("b", "renderKeys"), ("g", "renderKeys")):
        assert keys[kind][i] != after[kind][i]
    assert keys["renderKeys"]["a"] == after["renderKeys"]["a"]


def test_type_read_by_an_image_input_is_the_size_it_is_on_the_canvas(s):
    from cppn_studio.render.layer import PICTURE_PX, _layer_picture

    group(s, "t")
    for i in ("t", "g"):
        read = _layer_picture(i, W / H, s.ctx)
        with torch.no_grad():
            shown = layer_rgba(layer(s, i), s.doc.canvas, canvas_region(s.doc.canvas, PICTURE_PX, PICTURE_PX * H // W), s.ctx)
        assert levels(read, shown) == 0


def _changes_of_a_member(s):
    """Edits that change what the group "g" (p, and h: q and the network b) shows."""
    yield lambda: props(s, "p", opacity=0.3)
    yield lambda: props(s, "q", transform={"tx": 0.2})
    yield lambda: props(s, "h", blend="multiply")
    yield lambda: s.apply({"op": "add_effect", "id": "h", "kind": "invert"})
    yield lambda: s.apply({"op": "set_weights", "id": "b", "layer": 0, "neuron": 0, "input": 0, "value": 3.0})
    yield lambda: s.apply({"op": "set_mask", "id": "h", "mask": {"layer": "t", "channel": "alpha"}})
    yield lambda: s.apply({"op": "set_mask_props", "id": "h", "props": {"invert": True}})
    yield lambda: s.apply({"op": "set_text", "id": "t", "props": {"text": "Other"}})  # which only the mask reads
    yield lambda: s.apply({"op": "move_layers", "ids": ["p"], "above": "h"})
    yield lambda: s.apply({"op": "move_layers", "ids": ["p"], "above": "q"})


@pytest.mark.parametrize("goal", [{"source": "layer", "layer": "g"}, {"source": "layers"}])
def test_a_goal_follows_every_change_to_a_group(s, goal):
    group(s, "b", "q", id="h")
    group(s, "p", "h", blend="normal", target=goal["source"] == "layers")
    _train(s, "a", **goal)
    keys = [set(s.trainer._targets)]
    for change in _changes_of_a_member(s):
        change()
        _step(s)
        assert set(s.trainer._targets) - set().union(*keys), "the target was not worked out again"
        keys.append(set(s.trainer._targets))
    found = len(s.trainer._targets)
    props(s, "a", name="renamed")
    s.apply({"op": "fold_group", "id": "g", "folded": True})
    _step(s, 3)
    assert len(s.trainer._targets) == found
    s.train_stop()


def test_a_target_layers_weights_count(s):
    """Without any group: a network marked as target whose weights are edited is aimed at as it now is."""
    props(s, "b", target=True)
    _train(s, "a", source="layers")
    first = set(s.trainer._targets)
    s.apply({"op": "set_weights", "id": "b", "layer": 0, "neuron": 0, "input": 0, "value": 3.0})
    _step(s)
    assert set(s.trainer._targets) - first
    s.train_stop()


def test_a_target_that_reads_the_layer_in_training_follows_its_previews(s):
    s.apply({"op": "set_mask", "id": "q", "mask": {"layer": "a", "channel": "luma"}})
    s.apply({"op": "set_train", "id": "a", "props": {"preview_every": 3}})
    _train(s, "a", steps=1, source="layer", layer="q")
    counts = []
    for _ in range(6):
        _step(s)
        counts.append(len(s.trainer._targets))
    assert counts == [1, 2, 2, 2, 3, 3] or counts == [1, 1, 2, 2, 2, 3]
    s.train_stop()


def test_a_layer_is_not_trained_toward_its_own_group(s):
    group(s, "a", "p")
    s.apply({"op": "set_train", "id": "a", "props": {"objectives": [{"id": "o", "kind": "image", "source": "layer", "layer": "g"}]}})
    s.train_start("a")
    s.train_run(0.01)
    assert s.trainer.status == "stopped" and "group it is in" in s.trainer.message
    with pytest.raises(CommandError, match="group it is in"):
        s.objective_aim("a", "o")


@pytest.mark.parametrize("cmds", [
    [{"op": "set_mask", "id": "p", "mask": {"layer": "g", "channel": "alpha"}}],
    [{"op": "set_net", "id": "b", "props": {"image_inputs": [{"asset": "", "layer": "g"}]}}],
    [{"op": "set_mask", "id": "t", "mask": {"layer": "g", "channel": "alpha"}}, {"op": "set_mask", "id": "p", "mask": {"layer": "t", "channel": "alpha"}}],
    [{"op": "set_mask", "id": "t", "mask": {"layer": "g", "channel": "alpha"}}, {"op": "move_layers", "ids": ["t"], "above": "p"}],
    [{"op": "set_mask", "id": "t", "mask": {"layer": "g", "channel": "alpha"}}, {"op": "set_mask", "id": "g", "mask": {"layer": "t", "channel": "alpha"}}],
])
def test_loops_through_a_group_are_refused(s, cmds):
    group(s, "b", "p")
    for cmd in cmds[:-1]:
        s.apply(cmd)
    before = doc_to_json(s.doc)
    with pytest.raises(CommandError, match="loop"):
        s.apply(cmds[-1])
    assert doc_to_json(s.doc) == before


def test_a_group_may_be_masked_by_a_layer_in_it_and_by_itself(s):
    group(s, "p", "q")
    s.apply({"op": "set_mask", "id": "g", "mask": {"layer": "p", "channel": "alpha"}})
    assert levels(alone(s, "g")[..., 3], (alone(s, "p")[..., 3] + alone(s, "q")[..., 3] * (1 - alone(s, "p")[..., 3])) * alone(s, "p")[..., 3]) < 0.01
    s.apply({"op": "set_mask", "id": "g", "mask": {"layer": "g", "channel": "luma"}})
    assert torch.isfinite(raw(s)).all()


def test_turning_a_mask_round_is_a_change_to_what_reads_the_layer(s):
    """Without any group: the picture of a layer changes when its mask is inverted, and with it what reads that picture."""
    s.apply({"op": "paint", "id": "p", "on": "mask", "points": [[0.0, 0.0]], "size": 0.5, "opacity": 1.0, "erase": True})
    s.apply({"op": "set_net", "id": "b", "props": {"image_inputs": [{"asset": "", "layer": "p", "channels": "rgba"}]}})
    s.apply({"op": "set_mask", "id": "a", "mask": {"layer": "p", "channel": "alpha"}})
    keys, before = s.keys(), alone(s, "b")
    s.apply({"op": "set_mask_props", "id": "p", "props": {"invert": True}})
    after = s.keys()
    assert keys["renderKeys"]["b"] != after["renderKeys"]["b"] and keys["maskKeys"]["a"] != after["maskKeys"]["a"]
    assert levels(before, alone(s, "b")) > 0.5


# ----------------------------------------------------------- group and ungroup


def test_the_group_goes_where_the_topmost_layer_was(s):
    group(s, "a", "q", "p")
    assert tree(s) == ["b", ["g", "a", "p", "q"], "t"]
    s.undo()
    assert tree(s) == ["a", "b", "p", "q", "t"]
    s.redo()
    group(s, "p", "t", id="h")  # out of g, to the top
    assert tree(s) == ["b", ["g", "a", "q"], ["h", "p", "t"]]
    group(s, "b", "a", id="i")  # the topmost is in g: so is the new group
    assert tree(s) == [["g", ["i", "b", "a"], "q"], ["h", "p", "t"]]
    group(s, "g", "q", "h", id="j")  # q comes with g
    assert tree(s) == [["j", ["g", ["i", "b", "a"], "q"], ["h", "p", "t"]]]


def test_grouping_and_clipping(s):
    props(s, "p", clip=True)
    props(s, "q", clip=True)
    group(s, "b", "t")  # the base goes: what is clipped to it goes along above the group
    assert tree(s) == ["a", ["g", "b", "t"], "p", "q"] and layer(s, "p").clip
    s.undo()
    group(s, "p", "q")  # only what is clipped: the group is clipped in its place
    assert tree(s) == ["a", "b", ["g", "p", "q"], "t"]
    assert layer(s, "g").clip and not layer(s, "p").clip and not layer(s, "q").clip
    s.undo()
    before = look(s)
    group(s, "q")
    assert levels(before, look(s)) < 0.01
    s.undo()
    group(s, "a", "p")  # p leaves its base: it is clipped to nothing else, and q stays clipped to b
    assert tree(s) == ["b", "q", ["g", "a", "p"], "t"] and layer(s, "q").clip and not layer(s, "p").clip


def test_a_base_moved_into_the_group_clipped_to_it(s):
    group(s, "p", "q", clip=True)  # clipped to b
    group(s, "b", "q", id="h")
    assert tree(s) == ["a", ["g", "p", ["h", "b", "q"]], "t"] and not layer(s, "g").clip


def test_ungrouping_leaves_the_layers_in_its_place(s):
    group(s, "p", "q", id="h")
    group(s, "b", "h")
    s.apply({"op": "ungroup", "id": "g"})
    assert tree(s) == ["a", "b", ["h", "p", "q"], "t"] and s.notes == []
    with pytest.raises(CommandError, match="not a group"):
        s.apply({"op": "ungroup", "id": "b"})


@pytest.mark.parametrize("own", [{"opacity": 0.5}, {"blend": "difference"}, "mask", "effect"])
def test_ungrouping_says_when_the_groups_look_mattered(s, own):
    group(s, "p", "q", **(own if isinstance(own, dict) else {}))
    if own == "mask":
        s.apply({"op": "set_mask", "id": "g", "mask": {"layer": "t", "channel": "alpha"}})
    if own == "effect":
        s.apply({"op": "add_effect", "id": "g", "kind": "invert"})
    s.apply({"op": "ungroup", "id": "g"})
    assert s.notes == [UNGROUPED]


def test_ungrouping_says_nothing_when_the_look_made_no_difference(s):
    group(s, "p", "q", blend="normal")
    before = look(s)
    s.apply({"op": "ungroup", "id": "g"})
    assert s.notes == [] and levels(before, look(s)) < 1


def test_ungrouping_keeps_hidden_target_and_clipped(s):
    group(s, "p", "q", visible=False)
    before = raw(s)
    s.apply({"op": "ungroup", "id": "g"})
    assert torch.equal(before, raw(s))
    s.undo()
    props(s, "g", visible=True, target=True)
    before = look(s, target=True)
    s.apply({"op": "ungroup", "id": "g"})
    assert levels(before, look(s, target=True)) < 0.01 and layer(s, "p").target
    s.undo()
    props(s, "g", target=False, clip=True)
    s.apply({"op": "ungroup", "id": "g"})
    assert layer(s, "p").clip and layer(s, "q").clip


# ----------------------------------------------------------------- the order


def test_moving_layers_in_within_and_out(s):
    group(s, "p", "q")
    move = lambda *which, **to: s.apply({"op": "move_layers", "ids": list(which), **to})  # noqa: E731
    move("a", above="p")
    assert tree(s) == ["b", ["g", "p", "a", "q"], "t"]
    move("t", "b", below="p")
    assert tree(s) == [["g", "b", "t", "p", "a", "q"]]
    move("p", "t", above="g")
    assert tree(s) == [["g", "b", "a", "q"], "t", "p"]
    move("p", group="g")
    assert tree(s) == [["g", "b", "a", "q", "p"], "t"]
    move("b", group="")
    assert tree(s) == [["g", "a", "q", "p"], "t", "b"]
    group(s, "t", id="h")
    move("g", below="t")
    assert tree(s) == [["h", ["g", "a", "q", "p"], "t"], "b"]
    move("a", "q", "p", group="")
    assert tree(s) == [["h", ["g"], "t"], "b", "a", "q", "p"]  # an emptied group stays
    move("a", group="g")
    assert tree(s) == [["h", ["g", "a"], "t"], "b", "q", "p"]


@pytest.mark.parametrize("to", [{"group": "g"}, {"above": "p"}, {"above": "g"}, {"group": "h"}, {"above": "x"}, {"group": "a"}, {"above": "a", "below": "b"}, {"above": "a", "group": "h"}])
def test_a_place_that_is_not_there_is_refused(s, to):
    group(s, "p", id="h")
    group(s, "h", "q")
    before = doc_to_json(s.doc)
    with pytest.raises(CommandError):
        s.apply({"op": "move_layers", "ids": ["g"], **to})
    assert doc_to_json(s.doc) == before


def test_move_layer_by_index(s):
    group(s, "p", "q")  # a b p q g t
    s.apply({"op": "move_layer", "id": "a", "index": 2})  # between p and q
    assert tree(s) == ["b", ["g", "p", "a", "q"], "t"]
    s.apply({"op": "move_layer", "id": "a", "index": 1})  # under p: it stays in the group
    assert tree(s) == ["b", ["g", "a", "p", "q"], "t"]
    s.apply({"op": "move_layer", "id": "b", "index": 0})
    s.apply({"op": "move_layer", "id": "t", "index": 1})  # under a, from outside: it stays out
    assert tree(s) == ["b", "t", ["g", "a", "p", "q"]]
    s.apply({"op": "move_layer", "id": "g", "index": 3})  # with all it holds
    assert tree(s) == [["g", "a", "p", "q"], "b", "t"]
    with pytest.raises(CommandError):
        s.apply({"op": "move_layer", "id": "g", "index": 1})


def test_new_layers_go_in_the_group_of_the_one_they_are_put_above(s):
    group(s, "p", "q")
    asset = layer(s, "p").asset
    for cmd in ({"op": "add_pixels"}, {"op": "add_text", "props": {"text": "x"}}, {"op": "add_image", "asset": asset}, {"op": "add_cppn"}):
        i = s.apply({**cmd, "above": "p"})
        assert tree(s)[2] == ["g", "p", i, "q"]
        s.undo()
        i = s.apply({**cmd, "above": "g"})
        assert tree(s)[3] == i
        s.undo()
        i = s.apply({**cmd, "group": "g"})
        assert tree(s)[2] == ["g", "p", "q", i]
        s.undo()


def _broken(s):
    problem = check(s.doc.layers)
    ids_ = {l.id for l in s.doc.layers}
    return problem or [l.id for l in s.doc.layers if l.group and l.group not in ids_]


@pytest.mark.parametrize("seed", range(12))
def test_no_sequence_of_commands_breaks_a_run(s, seed):
    rng = random.Random(seed)
    done = {}
    s.copy_layers(["a"])
    history = [doc_to_json(s.doc)]

    def some(n=3):
        return rng.sample(ids(s), min(len(ids(s)), rng.randint(1, n)))

    for _ in range(60):
        pick, other = some(), rng.choice(ids(s))
        place = rng.choice([{"above": other}, {"below": other}, {"group": rng.choice(["", *(l.id for l in s.doc.layers if is_group(l))])}])
        cmd = rng.choice([
            {"op": "group", "ids": pick}, {"op": "group", "ids": pick}, {"op": "group", "ids": [], **place},
            {"op": "ungroup", "id": other}, {"op": "move_layers", "ids": pick, **place}, {"op": "move_layers", "ids": pick, **place},
            {"op": "move_layer", "id": other, "index": rng.randrange(len(ids(s)))}, {"op": "add_pixels", **place},
            {"op": "duplicate_layer", "id": other}, {"op": "duplicate_layers", "copies": [{"id": i} for i in pick]},
            {"op": "paste_layers", **place}, {"op": "merge_layers", "ids": pick}, {"op": "merge_visible"} if rng.random() < 0.2 else {"op": "stamp_visible"},
            {"op": "remove_layer", "id": other}, {"op": "set_layer", "id": other, "props": {"clip": True}}, {"op": "set_layer", "id": other, "props": {"target": rng.random() < 0.5}},
            {"op": "set_mask", "id": other, "mask": {"layer": pick[0], "channel": "alpha"}}, "undo", "redo", "copy",
        ])
        if cmd == "undo" or cmd == "redo":
            getattr(s, cmd)()
        elif cmd == "copy":
            s.copy_layers(pick)
        elif len(ids(s)) < 25 or cmd["op"] in ("remove_layer", "merge_visible"):
            if cmd["op"] == "remove_layer" and len(ids(s)) < 4:
                continue
            before = doc_to_json(s.doc)
            try:
                s.apply(cmd)
                done[cmd["op"]] = done.get(cmd["op"], 0) + 1
                if cmd["op"] in ("group", "move_layers", "move_layer", "ungroup"):  # nothing is lost on the way
                    was = {l["id"] for l in json.loads(before)["layers"]}
                    assert was ^ set(ids(s)) == ({"group": {i for i in ids(s) if i not in was}, "ungroup": {cmd.get("id")}}.get(cmd["op"], set())), cmd
            except CommandError as e:
                assert "bad command" not in str(e), cmd
                assert doc_to_json(s.doc) == before
        assert not _broken(s), cmd
        validate(s.doc)
        for l in s.doc.layers:
            if isinstance(l, CPPNLayer):
                s.ctx.nets.get(l)
    assert len(done) > 6 and torch.isfinite(raw(s)).all() and torch.isfinite(raw(s, target=True)).all()
    last = doc_to_json(s.doc)
    steps = 0
    while s.undo():
        assert not _broken(s)
        steps += 1
    assert doc_to_json(s.doc) == history[0]
    while s.redo():
        steps -= 1
    assert steps == 0 or doc_to_json(s.doc) != last  # undone steps from before the end may be redone as well
    assert not _broken(s)


# --------------------------------------------------------------- one command


def test_deleting_a_group_deletes_all_of_it_and_undo_brings_back_the_weights(s):
    s.apply({"op": "set_weights", "id": "b", "layer": 0, "neuron": 0, "input": 0, "value": 3.0})
    group(s, "b", "p", id="h")
    group(s, "h", "q")
    before, text = raw(s), doc_to_json(s.doc)
    s.apply({"op": "remove_layer", "id": "g"})
    assert ids(s) == ["a", "t"] and s._undo[-1].label == "Delete group"
    s.undo()
    assert doc_to_json(s.doc) == text and torch.equal(before, raw(s))
    s.redo()
    assert ids(s) == ["a", "t"]


def test_folding_is_saved_but_is_no_undo_step(s):
    group(s, "p", "q")
    steps = len(s._undo)
    s.apply({"op": "fold_group", "id": "g", "folded": True})
    assert len(s._undo) == steps and s.state()["doc"]["layers"][4]["folded"]
    s.dirty = False
    props(s, "a", opacity=0.5)
    s.undo()
    assert layer(s, "g").folded
    s.apply({"op": "fold_group", "id": "g", "folded": False})
    s.redo()
    assert not layer(s, "g").folded
    s.undo()
    assert s._redo  # folding took nothing that could be redone
    s.apply({"op": "fold_group", "id": "g", "folded": True})
    assert s._redo
    for bad in ({"id": "a", "folded": True}, {"id": "g", "folded": 1}, {"id": "g"}):
        with pytest.raises(CommandError):
            s.apply({"op": "fold_group", **bad})


@pytest.mark.parametrize("op", ["rasterize_layer", "apply_effects", "apply_mask"])
def test_a_group_is_not_made_pixels_but_by_merging(s, op):
    group(s, "p", "q")
    s.apply({"op": "add_effect", "id": "g", "kind": "blur"})
    s.apply({"op": "set_mask", "id": "g", "mask": {"layer": "t", "channel": "alpha"}})
    with pytest.raises(CommandError, match="merge"):
        s.apply({"op": op, "id": "g"})


def test_painting_a_groups_mask(s):
    group(s, "p", "q")
    whole = alone(s, "g")
    stroke = {"points": [[0.0, 0.0]], "size": 0.6, "opacity": 1.0}
    s.apply({"op": "paint", "id": "g", "on": "mask", "erase": True, **stroke})
    assert layer(s, "g").mask.linked and float(alone(s, "g")[H // 2, W // 2, 3]) < 1e-6 and levels(whole[0], alone(s, "g")[0]) == 0
    with pytest.raises(CommandError, match="group cannot be painted"):
        s.apply({"op": "paint", "id": "g", "on": "layer", "erase": False, **stroke})
    s.apply({"op": "clear", "id": "g", "selection": {"shape": "rect", "box": [-2, -2, 0, 2]}})
    assert float(alone(s, "g")[:, : W // 2 - 2, 3].max()) < 1e-6


def test_a_new_canvas_size_keeps_the_arrangement(s):
    group(s, "p", "q")
    s.apply({"op": "paint", "id": "g", "on": "mask", "points": [[0.3, 0.2]], "size": 0.6, "opacity": 1.0, "erase": True})
    before = alone(s, "g")
    s.apply({"op": "set_canvas", "props": {"width_px": W * 2, "height_px": H * 2}})
    with torch.no_grad():
        after = layer_rgba(layer(s, "g"), s.doc.canvas, canvas_region(s.doc.canvas, W, H), s.ctx)
    assert levels(flat(before), flat(after)) < 3


# ------------------------------------------------------- moving and scaling


CASES = json.loads((Path(__file__).parent / "fixtures" / "place_group.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_placements_are_those_the_canvas_works_out(case):
    """The same file is read by frontend/src/multi.test.ts."""
    how = {k: v for k, v in case["how"].items()}
    got = placed(Transform(**case["from"]), how.get("about", [0, 0]), how.get("scale", [1, 1]), how.get("rotate", 0.0), how.get("move", [0, 0]))
    for key, value in case["to"].items():
        assert getattr(got, key) == pytest.approx(value, abs=1e-9), key


def test_moving_a_group_moves_all_it_holds_and_its_linked_mask(s):
    group(s, "q", id="h")
    group(s, "p", "h", blend="normal")
    for i in ("g", "h"):
        s.apply({"op": "paint", "id": i, "on": "mask", "points": [[0.0, 0.0]], "size": 0.6, "opacity": 1.0, "erase": True})
    before, steps = alone(s, "g"), len(s._undo)
    s.apply({"op": "transform_layers", "ids": ["g", "q"], "move": [10 * 2 / H, 0]})  # q is in g: moved once
    assert levels(flat(before)[:, 5:-15], flat(alone(s, "g"))[:, 15:-5]) < 0.5
    assert layer(s, "q").transform.tx == pytest.approx(0.5) and len(s._undo) == steps + 1
    assert s._undo[-1].label == "Transform group"
    s.undo()
    assert levels(before, alone(s, "g")) == 0
    s.apply({"op": "set_mask_props", "id": "g", "props": {"linked": False}})
    was = layer(s, "g").mask.transform
    s.apply({"op": "transform_layers", "ids": ["g"], "move": [0.5, 0]})
    assert layer(s, "g").mask.transform == was  # let go of: it stays, as a layer's does


@pytest.mark.parametrize("how", [{"rotate": 3.141592653589793}, {"scale": [-1, 1]}, {"scale": [-1, -1]}])
def test_turning_and_flipping_a_group_about_the_middle(s, how):
    group(s, "p", "q", "b", blend="normal")
    s.apply({"op": "paint", "id": "g", "on": "mask", "points": [[0.4, 0.3]], "size": 0.6, "opacity": 1.0, "erase": True})
    before = flat(alone(s, "g"))
    s.apply({"op": "transform_layers", "ids": ["g"], "about": [0, 0], **how})
    sides = (1,) if how.get("scale") == [-1, 1] else (0, 1)
    assert levels(before.flip(sides), flat(alone(s, "g"))) < 1.5


HOWS = [{"move": [0.3, -0.2]}, {"rotate": 1.5707963267948966}, {"scale": 0.5}, {"scale": [-1, 1]}, {"scale": 0.6, "rotate": 0.5, "move": [0.2, 0.1]}]


def _blobs(s):
    """Two soft spots in the middle of the canvas, as "p" and "q"."""
    for i, colour, at in (("p", "#ff4020", [-0.2, -0.1]), ("q", "#20a0ff", [0.2, 0.15])):
        s.apply({"op": "clear", "id": i, "selection": {"shape": "rect", "box": [-2, -2, 2, 2]}})
        s.apply({"op": "paint", "id": i, "on": "layer", "points": [at], "size": 0.7, "feather": 1.0, "colour": colour, "opacity": 1.0, "erase": False})


PLACED = [kind for kind, mod in effects().items() if any(p.kind == "point" or p.unit in ("size", "angle") for p in mod.SPEC.params)]


def _moved(doc, i, how):
    """The document with a layer (a group with all in it) moved by hand, about the point the tests use."""
    scale = how.get("scale", 1)
    place = (scale if isinstance(scale, list) else [scale, scale], how.get("rotate", 0), how.get("move", [0, 0]))
    ids_ = {l.id for l in moved_with(doc.layers, [i])[0]}
    return dataclasses.replace(doc, layers=[dataclasses.replace(l, transform=placed(l.transform, (0.1, 0), *place)) if l.id in ids_ else l for l in doc.layers])


@pytest.mark.parametrize("kind", PLACED)
def test_effects_on_a_group_follow_it(s, kind):
    """As on a layer of pixels that holds the same and is moved alike."""
    _blobs(s)
    group(s, "p", "q", blend="normal")
    s.apply({"op": "add_effect", "id": "g", "kind": kind})
    one = _as_one_layer(s, "g")
    for how in HOWS:
        s.apply({"op": "transform_layers", "ids": ["g"], "about": [0.1, 0], **how})
        want, got = look(s, doc=_moved(one, "g", how)), look(s)
        assert float((got - want).abs().mean()) * 255 < (1 if "scale" in how and how["scale"] != [-1, 1] else 0.01), how  # resized, pixels are sampled afresh
        if kind in ("twirl", "mirror", "polar", "repeat") and "rotate" not in how:
            layer(s, "g").transform = Transform()
            assert float((look(s) - want).abs().mean()) * 255 > 0.1  # the placement is what does it
        s.undo()
    assert layer(s, "g").transform == Transform()


def test_effects_on_groups_in_a_group_follow_too(s):
    _blobs(s)
    group(s, "p", id="h")
    group(s, "h", "q", blend="normal")
    s.apply({"op": "add_effect", "id": "h", "kind": "twirl"})
    s.apply({"op": "add_effect", "id": "g", "kind": "drop_shadow"})
    one, before, keys = _as_one_layer(s, "h"), doc_to_json(s.doc), s.keys()["renderKeys"]
    for how in HOWS:
        s.apply({"op": "transform_layers", "ids": ["g"], "about": [0.1, 0], **how})
        assert float((look(s) - look(s, doc=_moved(one, "g", how))).abs().mean()) * 255 < 1
        assert layer(s, "h").transform == layer(s, "g").transform != Transform()
        s.undo()
        assert doc_to_json(s.doc) == before
    s.apply({"op": "place_layers", "layers": {"h": {"tx": 0.3}}})  # the inner one's alone: its twirl moves
    assert s.keys()["renderKeys"]["g"] != keys["g"] and s.keys()["renderKeys"]["h"] == keys["h"]
    s.undo()
    s.apply({"op": "transform_layers", "ids": ["p"], "move": [0.2, 0]})  # a member alone takes no group along
    assert layer(s, "h").transform == layer(s, "g").transform == Transform()


def test_a_groups_placement_moves_nothing_but_its_effects(s):
    group(s, "p", "q", blend="normal")
    s.apply({"op": "paint", "id": "g", "on": "mask", "points": [[0.3, 0.2]], "size": 0.6, "opacity": 1.0, "erase": True})
    before, keys = raw(s), s.keys()
    s.apply({"op": "place_layers", "layers": {"g": {"tx": 0.4, "rotation": 1.0, "scale_x": 2.0, "scale_y": -1.0}}})
    assert torch.equal(before, raw(s)) and s.keys() == keys
    s.apply({"op": "paint", "id": "g", "on": "mask", "points": [[-0.5, 0.0]], "size": 0.4, "opacity": 1.0, "erase": True})
    assert float(alone(s, "g")[H // 2, W // 2 - H // 4, 3]) < 1e-6  # painted where the brush was
    s.apply({"op": "set_mask", "id": "t", "mask": {"layer": "g", "channel": "alpha"}})
    s.apply({"op": "add_effect", "id": "g", "kind": "twirl"})
    mask = s.keys()["maskKeys"]["t"]
    s.apply({"op": "place_layers", "layers": {"g": {"tx": 0.1}}})
    assert s.keys()["maskKeys"]["t"] != mask
    s.apply({"op": "duplicate_layer", "id": "g", "copy": "g2"})
    assert layer(s, "g2").transform == layer(s, "g").transform and levels(alone(s, "g"), alone(s, "g2")) == 0


def test_a_group_is_scaled_about_the_middle_of_what_it_shows(s):
    s.apply({"op": "add_pixels", "id": "r"})
    s.apply({"op": "fill", "id": "r", "colour": "#ffffff", "selection": {"shape": "rect", "box": [-1.0, -0.5, 0.0, 0.5]}})
    group(s, "r")
    s.apply({"op": "transform_layers", "ids": ["g"], "scale": 0.5})
    shown = (alone(s, "g")[..., 3] > 0.5).nonzero()
    x, y = shown[:, 1].float().mean() + 0.5, shown[:, 0].float().mean() + 0.5
    assert abs(float(x) / H * 2 - 1.5 + 0.5) < 0.06 and abs(float(y) / H * 2 - 1) < 0.06


def test_a_drag_places_layers_and_masks_as_one_step(s):
    group(s, "p", "q")
    s.apply({"op": "paint", "id": "g", "on": "mask", "points": [[0.0, 0.0]], "size": 0.6, "opacity": 1.0, "erase": True})
    steps, before = len(s._undo), doc_to_json(s.doc)
    for x in (0.1, 0.2, 0.3):
        s.apply({"op": "place_layers", "ids": ["g"], "layers": {"p": {"tx": x}, "q": {"tx": x}, "g": {"tx": x}}, "masks": {"g": {"tx": x}}}, gesture="drag")
    assert len(s._undo) == steps + 1 and s._undo[-1].label == "Transform group" and s._undo[-1].row()["layer"] == "Group 1"
    assert [layer(s, i).transform.tx for i in "pq"] == [0.3, 0.3] and layer(s, "g").mask.transform.tx == 0.3
    s.apply({"op": "place_layers", "ids": ["g"], "layers": {"p": {"tx": 0.0}, "q": {"tx": 0.0}, "g": {"tx": 0.0}}, "masks": {"g": {"tx": 0.0}}}, gesture="drag")
    assert len(s._undo) == steps and json.loads(doc_to_json(s.doc)) == json.loads(before)  # back where it began


@pytest.mark.parametrize("cmd", [
    {"op": "set_layer", "id": "g", "props": {"transform": {"tx": 1}}},
    {"op": "place_layers", "layers": {"g": {"tx": "x"}}},
    {"op": "place_layers", "masks": {"g": {"tx": 1}}},
    {"op": "place_layers"},
    {"op": "place_layers", "layers": {"p": {"scale_x": 0}}},
    {"op": "transform_layers", "ids": ["g"]},
    {"op": "transform_layers", "ids": [], "move": [1, 1]},
    {"op": "transform_layers", "ids": ["g"], "scale": 0},
    {"op": "transform_layers", "ids": ["g"], "move": [1, "x"]},
    {"op": "transform_layers", "ids": ["g"], "rotate": float("nan")},
])
def test_bad_placements_are_refused(s, cmd):
    group(s, "p", "q")
    before = doc_to_json(s.doc)
    with pytest.raises(CommandError):
        s.apply(cmd)
    assert doc_to_json(s.doc) == before


# ----------------------------------------------------------- copies and paste


def test_duplicating_a_group(s):
    s.apply({"op": "set_weights", "id": "b", "layer": 0, "neuron": 0, "input": 0, "value": 3.0})
    s.apply({"op": "set_mask", "id": "p", "mask": {"layer": "b", "channel": "alpha"}})
    group(s, "b", "p", id="h")
    group(s, "h", "q", blend="normal")
    s.apply({"op": "duplicate_layer", "id": "g", "copy": "g2", "members": {"b": "b2", "h": "h2", "p": "p2"}})
    q2 = next(i for i in ids(s) if i not in "a b p q t g h g2 h2 b2 p2".split())
    assert tree(s) == ["a", ["g", ["h", "b", "p"], "q"], ["g2", ["h2", "b2", "p2"], q2], "t"]
    assert [layer(s, i).name for i in ("g2", "h2", "b2")] == ["Group 2 copy", "Group 1", "b"]
    assert layer(s, "p2").mask.layer == "b2" and layer(s, "p").mask.layer == "b"
    assert levels(alone(s, "g"), alone(s, "g2")) == 0 and s._undo[-1].label == "Duplicate group"
    text = doc_to_json(s.doc)
    s.undo()
    s.redo()
    assert doc_to_json(s.doc) == text and levels(alone(s, "g"), alone(s, "g2")) == 0
    for bad in ({"copy": "a"}, {"members": {"b": "a"}}, {"members": {"b": "z", "p": "z"}}):
        with pytest.raises(CommandError):
            s.apply({"op": "duplicate_layer", "id": "g", **bad})


def test_a_layer_and_its_group_copied_at_once(s):
    group(s, "b", "p")
    s.apply({"op": "duplicate_layers", "copies": [{"id": "b", "copy": "b2"}, {"id": "g", "copy": "g2"}]})
    assert [len(x) for x in tree(s) if isinstance(x, list)] == [4, 3]


def test_copying_a_group_into_another_project(s, tmp_path):
    s.train_anchor("b")
    s.apply({"op": "set_mask", "id": "p", "mask": {"layer": "b", "channel": "alpha"}})
    group(s, "b", "p", id="h")
    group(s, "h", "q", blend="normal")
    s.apply({"op": "paint", "id": "g", "on": "mask", "points": [[0.0, 0.0]], "size": 0.6, "opacity": 1.0, "erase": True})
    before = alone(s, "g")
    assert s.copy_layers(["g", "p"]) == 1
    s.new(W, H, 300)
    first = ids(s)[0]
    made = s.apply({"op": "paste_layers", "above": first})
    b, p, h, q, g = ids(s)[1:]
    assert g == made and tree(s) == [first, [g, [h, b, p], q]]
    assert layer(s, p).mask.layer == b and s.ctx.nets.anchor(layer(s, b)) is not None
    assert levels(before, alone(s, g)) == 0
    s.save(tmp_path / "n.cppn")
    s.open(tmp_path / "n.cppn")
    assert levels(before, alone(s, g)) == 0
    s.copy_layers([q])
    made = s.apply({"op": "paste_layers", "above": q})
    assert tree(s)[1] == [g, [h, b, p], q, made]


def test_copying_the_pixels_of_a_group(s):
    group(s, "p", "q", blend="normal", opacity=0.5)
    s.apply({"op": "add_effect", "id": "g", "kind": "invert"})
    before = alone(s, "g", opacity=False)
    s.copy_pixels("g", {"shape": "rect", "box": [-1.5, -1, 1.5, 1]})
    made = s.apply({"op": "paste_layers"})
    assert levels(flat(before), flat(alone(s, made))) < 1.5


# ------------------------------------------------------------------- merging


def _merge(s, *which):
    s.notes.clear()
    return s.apply({"op": "merge_layers", "ids": list(which)})


@pytest.mark.parametrize("blend", ["normal", "overlay", "multiply"])
def test_a_group_on_a_blend_mode_merges_into_the_same_picture(s, blend):
    props(s, "p", blend="multiply")
    props(s, "q", visible=False)
    group(s, "b", "p", "q", blend=blend, opacity=0.7)
    s.apply({"op": "add_effect", "id": "g", "kind": "drop_shadow"})
    s.apply({"op": "set_mask", "id": "g", "mask": {"layer": "t", "channel": "alpha", "invert": True}})
    s.apply({"op": "set_mask", "id": "t", "mask": {"layer": "a", "channel": "luma"}})
    before, text = look(s), doc_to_json(s.doc)
    assert _merge(s, "g") == "g"
    one = layer(s, "g")
    assert tree(s) == ["a", "g", "t"] and s.notes == []
    assert (one.kind, one.name, one.blend, one.opacity, one.mask, one.effects) == ("pixels", "Group 1", blend, 1.0, None, [])
    assert levels(before, look(s)) < 2.5
    s.undo()
    assert doc_to_json(s.doc) == text and levels(before, look(s)) == 0


def test_merging_a_pass_through_group_that_blends_with_what_is_below_says_so(s):
    props(s, "p", blend="multiply")
    group(s, "p", "q")
    _merge(s, "g")
    assert layer(s, "g").blend == "normal" and s.notes == [f"Merged. The picture changed: {BLENDED}."]


def test_a_merged_group_is_read_and_clipped_to_as_before(s):
    group(s, "p", "q")
    props(s, "t", clip=True)
    s.apply({"op": "set_mask", "id": "a", "mask": {"layer": "g", "channel": "alpha"}})
    s.apply({"op": "set_mask", "id": "b", "mask": {"layer": "p", "channel": "alpha"}})
    before = look(s)
    _merge(s, "g")
    assert tree(s) == ["a", "b", "g", "t"] and layer(s, "t").clip
    assert layer(s, "a").mask.layer == "g" and layer(s, "b").mask.layer == "g"
    assert s.notes and levels(before, look(s)) > 1  # b was masked by p alone


def test_a_clipped_group_merges_into_a_clipped_layer(s):
    s.apply({"op": "move_layers", "ids": ["t"], "below": "p"})
    group(s, "p", "q")
    props(s, "g", clip=True, blend="screen")
    before = look(s)
    _merge(s, "g")
    assert tree(s) == ["a", "b", "t", "g"] and layer(s, "g").clip and layer(s, "g").blend == "screen" and s.notes == []
    assert levels(before, look(s)) < 1.6


def test_merging_inside_a_group_stays_in_it_without_its_look(s):
    group(s, "p", "q", "t", opacity=0.5, blend="multiply")
    s.apply({"op": "add_effect", "id": "g", "kind": "invert"})
    before = look(s)
    assert _merge(s, "q") == "p"
    assert tree(s) == ["a", "b", ["g", "p", "t"]] and s.notes == [] and levels(before, look(s)) < 1.6
    with pytest.raises(CommandError, match="no layer below"):
        _merge(s, "p")
    _merge(s, "p", "t")
    assert tree(s) == ["a", "b", ["g", "p"]] and s.notes == [] and levels(before, look(s)) < 2.6


def test_merging_layers_of_different_groups(s):
    """The result is in the topmost one's group, whose look is not baked in; the other group's is."""
    group(s, "p", id="h", opacity=0.4)
    group(s, "q", "t", opacity=0.5)
    p, q = look(s, only={"p"}), flat(alone(s, "q"))
    _merge(s, "p", "q")
    assert tree(s) == ["a", "b", ["g", "p", "t"]]  # h was left with nothing
    assert levels(flat(alone(s, "p")), q + p * (1 - q[..., 3:])) < 1.6


def test_a_group_merges_with_layers_and_into_the_one_below(s):
    props(s, "p", blend="multiply")
    group(s, "p", "q", opacity=0.6)
    before = look(s)
    assert _merge(s, "a", "b", "g") == "a"
    assert tree(s) == ["a", "t"] and s.notes == [] and levels(before, look(s)) < 1.6
    s.undo()
    _merge(s, "t")  # the one below is the group
    assert tree(s) == ["a", "b", "g"] and layer(s, "g").kind == "pixels"


def test_merge_visible_and_stamp_with_groups(s):
    props(s, "p", blend="multiply")
    props(s, "t", visible=False)
    group(s, "p", id="h", opacity=0.5)
    group(s, "h", "q", "t", blend="screen")
    before = look(s)
    s.apply({"op": "stamp_visible", "id": "stamp"})
    assert tree(s)[-1] == "stamp" and levels(before, look(s)) < 1.6
    s.undo()
    s.notes.clear()
    s.apply({"op": "merge_visible"})
    assert tree(s) == [["g", "t"], "a"] and s.notes == [] and levels(before, look(s)) < 1.6  # t is hidden: it stays, in its group


def test_targets_in_a_merged_group_stay(s):
    group(s, "p", "q", "t", blend="normal")
    props(s, "q", target=True)
    aim, before = look(s, target=True), look(s)
    _merge(s, "g")
    assert tree(s) == ["a", "b", "q", "g"] and layer(s, "q").target and not layer(s, "g").target
    assert s.notes == [] and levels(before, look(s)) < 1.6 and levels(aim, look(s, target=True)) < 0.1
    s.undo()
    props(s, "g", target=True)
    aim = look(s, target=True)
    _merge(s, "g")
    assert tree(s) == ["a", "b", "g"] and layer(s, "g").target and levels(aim, look(s, target=True)) < 1.6


@pytest.mark.parametrize("case", ["hidden", "empty", "holds only hidden"])
def test_a_group_with_nothing_to_show_does_not_merge(s, case):
    group(s, *([] if case == "empty" else ["p", "q"]))
    if case == "hidden":
        props(s, "g", visible=False)
    if case == "holds only hidden":
        props(s, "p", visible=False)
        props(s, "q", visible=False)
    before = doc_to_json(s.doc)
    with pytest.raises(CommandError):
        _merge(s, "g")
    assert doc_to_json(s.doc) == before


@pytest.mark.parametrize("seed", range(12))
def test_random_merges_look_the_same_or_say_so(s, seed):
    rng = random.Random(seed)
    _random_looks(s, rng)
    for n in range(3):
        group(s, *rng.sample(ids(s), rng.randint(1, 3)), id=f"g{n}", blend=rng.choice([PASS_THROUGH, "normal", "multiply"]), opacity=rng.choice([1, 0.6]))
    text, before = doc_to_json(s.doc), (look(s), look(s, target=True))
    for which in [["merge_visible"], *(rng.sample(ids(s), rng.randint(1, 3)) for _ in range(4))]:
        s.notes.clear()
        try:
            s.apply({"op": "merge_visible"} if which == ["merge_visible"] else {"op": "merge_layers", "ids": which})
        except CommandError as e:
            assert "bad command" not in str(e)
            continue
        off = torch.maximum((before[0] - look(s)).abs().amax(-1), (before[1] - look(s, target=True)).abs().amax(-1)) * 255
        assert s.notes or int((off > 8).sum()) <= 12, (which, "the picture changed, and no note")
        if which == ["merge_visible"]:
            assert levels(before[0], look(s)) < 2.6 or s.notes
        s.undo()
        assert doc_to_json(s.doc) == text and levels(before[0], look(s)) == 0


# ------------------------------------------------------------------- training


def test_a_run_goes_on_while_its_group_changes(s):
    group(s, "b", "p", blend="overlay")
    _train(s, "b")
    for cmd in (
        {"op": "transform_layers", "ids": ["g"], "move": [0.1, 0]}, {"op": "set_layer", "id": "g", "props": {"visible": False}},
        {"op": "group", "ids": ["g", "q"], "id": "h"}, {"op": "ungroup", "id": "g"}, {"op": "move_layers", "ids": ["b"], "group": ""},
    ):
        s.apply(cmd)
        _step(s)
        assert s.trainer.status == "running", cmd
    s.train_stop()
    assert s.undo() and layer(s, "b").group == "h"


@pytest.mark.parametrize("cmd", [{"op": "remove_layer", "id": "h"}, {"op": "merge_layers", "ids": ["h"]}])
def test_deleting_or_merging_the_group_of_a_run_ends_it_first(s, cmd):
    group(s, "b", "p")
    group(s, "g", "q", id="h")
    _train(s, "b")
    s.apply(cmd)
    assert s.trainer.status == "stopped" and s._undo[-2].label == "Train layer"
    s.undo()
    assert layer(s, "b").trained_steps == 2 and s.ctx.nets.training(layer(s, "b"))["step"] == 2


def test_changes_inside_a_target_group_are_marked_on_the_chart(s):
    group(s, "p", "q", target=True)
    _train(s, "b", source="layers")
    props(s, "p", opacity=0.4)
    props(s, "g", opacity=0.9)
    props(s, "t", opacity=0.9)
    s.apply({"op": "fold_group", "id": "g", "folded": True})
    assert [e["text"] for e in s.train_events_of("b")] == ["Target layer p changed", "Target layer Group 1 changed"]
    s.train_stop()


# ---------------------------------------------------------------- everywhere else


def test_layer_export_lists_the_groups(s, tmp_path):
    from cppn_studio.export.export import export_layers
    from cppn_studio.export.options import ExportOptions

    opts = ExportOptions(W, H, 72)
    export_layers(s.doc, s.ctx, tmp_path / "plain", opts)
    assert all("groups" not in e for e in json.loads((tmp_path / "plain" / "manifest.json").read_text()))
    group(s, "p", id="h", visible=False)
    group(s, "q", id="i", opacity=0.5)
    group(s, "b", "h", "i", blend="multiply")
    files = export_layers(s.doc, s.ctx, tmp_path / "out", opts)
    listed = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert [e["name"] for e in listed] == ["a", "b", "q", "t"] and len(files) == 4
    assert [[(g["id"], g["blend"], g["opacity"]) for g in e.get("groups", [])] for e in listed] == [[], [("g", "multiply", 1)], [("g", "multiply", 1), ("i", PASS_THROUGH, 0.5)], []]
    props(s, "g", target=True)
    assert len(export_layers(s.doc, s.ctx, tmp_path / "less", opts)) == 2


def test_history_pictures_and_thumbnails(s):
    import io

    import numpy as np
    from PIL import Image

    from cppn_studio.app.history import StepPictures
    from cppn_studio.composite.compositor import thumbnail

    group(s, "b", "p", blend="difference")
    s.apply({"op": "add_effect", "id": "g", "kind": "invert"})
    s.apply({"op": "set_mask", "id": "a", "mask": {"layer": "g", "channel": "luma"}})
    s.apply({"op": "set_canvas", "props": {"background": "#ffffff"}})
    pictures = StepPictures(s)
    while pictures.draw_next(lambda: False):
        pass
    assert all(data for _, data in pictures.kept.values())
    last = np.asarray(Image.open(io.BytesIO(pictures.kept[s._undo[-1].id][1])).convert("RGB")).astype(int)
    now = np.asarray(Image.fromarray(thumbnail(s.doc, s.ctx, last.shape[1]))).astype(int)
    assert np.abs(last - now).mean() < 10


def test_the_mcp_tools_know_groups(s, tmp_path):
    from cppn_studio.mcp.studio import Studio

    studio = Studio(s.device, tmp_path / "mcp")
    studio.session = s
    said = studio.call("apply", {"commands": [{"op": "group", "ids": ["p", "q"], "id": "g"}, {"op": "set_layer", "id": "g", "props": {"opacity": 0.5}}]})
    assert "new layer ids: g" in said[0]["text"]
    lines = studio.call("get_document", {})[0]["text"].splitlines()
    assert lines[3].startswith("      p  ") and lines[5].startswith("  g  'Group 1'  group  pass_through 50%  2 layer(s)")
    assert studio.call("render", {"layer": "g", "width": 64})[0]["type"] == "image"


def test_the_command_line_lists_groups(s, tmp_path, capsys):
    from cppn_studio.cli import main

    group(s, "p", "q")
    s.save(tmp_path / "g.cppn")
    try:
        main(["info", str(tmp_path / "g.cppn")])
    except SystemExit as e:
        assert not e.code
    assert "Group 1" in capsys.readouterr().out


def test_a_document_without_groups_says_nothing_about_them(s):
    state = json.dumps(s.state())
    assert '"group"' not in state and "folded" not in state


TREES = json.loads((Path(__file__).parent / "fixtures" / "group_tree.json").read_text(encoding="utf-8"))


def test_the_order_after_each_edit_is_what_the_page_works_out(s, monkeypatch):
    """The same file is read by frontend/src/layers/tree.test.ts: small documents, an edit of each, and what comes of it."""
    monkeypatch.setattr(s, "_looks_change", lambda doc: False)  # the layers have no pixels
    marks = {"v": "visible", "c": "clip", "t": "target"}

    def made(i, group, flags):
        looks = {name: mark in flags for mark, name in marks.items()} | {"group": group}
        return GroupLayer(id=i, name=i, **looks) if flags[0] == "g" else ImageLayer(id=i, name=i, asset="", kind="pixels", **looks)

    def row(l):
        return [l.id, l.group, ("g" if is_group(l) else "p") + "".join(m for m, name in marks.items() if getattr(l, name))]

    for case in TREES:
        s.doc.layers, cmd = [made(*r) for r in case["layers"]], case["cmd"]
        if cmd["op"].startswith("merge"):
            try:
                taken = merging.merged_by(s.doc.layers, cmd)
            except ValueError:
                assert "refused" in case, case
                continue
            group = "" if cmd["op"] == "merge_visible" else layer(s, taken[-1]).group
            result = ImageLayer(id=taken[0], name="m", asset="", kind="pixels", group=group)
            _, gone = merging.stacked(s.doc.layers, taken, result, merging.showing(s.doc.layers, with_groups=True)[taken[0]])
            assert (taken, sorted(gone)) == (case["taken"], case["gone"]), case
            continue
        if "refused" in case:
            continue
        doc = copy.deepcopy(s.doc)
        getattr(s, f"_op_{cmd['op']}")(doc, cmd)
        assert [row(l) for l in doc.layers] == case["after"], case


def test_selecting_the_pixels_of_a_group_selects_what_it_shows(s):
    """After its effects and mask, without its opacity; and what is marked as target in it is left out."""
    group(s, "p", "q", blend="multiply", opacity=0.3)
    s.apply({"op": "paint", "id": "g", "on": "mask", "points": [[0.4, 0.3]], "size": 0.6, "opacity": 1.0, "erase": True})
    s.apply({"op": "add_effect", "id": "g", "kind": "blur"})
    want = layer_rgba(layer(s, "g"), s.doc.canvas, canvas_region(s.doc.canvas, W, H), s.ctx, bake_opacity=False)[..., 3]
    s.apply({"op": "select_pixels", "id": "g", "on": "layer"})
    grey, x0, y0 = s._as_picture(s.doc, s.doc.selection)
    got = torch.zeros(H, W)
    got[y0 : y0 + grey.shape[0], x0 : x0 + grey.shape[1]] = torch.from_numpy(grey.copy()).float() / 255
    assert want.max() > 0.5 and (got - want.cpu()).abs().max() < 1 / 255 + 1e-6


MASKED = json.loads((Path(__file__).parent / "fixtures" / "mask_extent.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", MASKED, ids=[c["name"] for c in MASKED])
def test_what_a_mask_shows_is_where_the_canvas_has_it(case):
    """The same file is read by frontend/src/transformBox.test.ts."""
    mask = Mask(fill=case["mask"]["fill"], invert=case["mask"]["invert"], transform=Transform(**case["mask"]["transform"]))
    got = mask_extent(case["frame"], case["content"], mask)
    assert got == (None if case["to"] is None else pytest.approx(case["to"], abs=1e-9))


def test_a_masked_layer_reaches_as_far_as_its_mask_shows(s):
    canvas = s._extent(s.doc, layer(s, "a"))
    assert canvas == (-1.5, -1.0, 1.5, 1.0)
    s.apply({"op": "fill", "id": "a", "on": "mask", "colour": "#000000"})
    assert s._extent(s.doc, layer(s, "a")) == canvas  # nothing shows: there is no box to go by
    s.apply({"op": "paint", "id": "a", "on": "mask", "points": [[0.5, 0.2]], "size": 0.6, "opacity": 1.0, "erase": False})
    small = s._extent(s.doc, layer(s, "a"))
    assert small == pytest.approx((0.2, -0.1, 0.8, 0.5), abs=0.06)
    s.apply({"op": "set_layer", "id": "a", "props": {"transform": {"tx": 0.3, "rotation": 0.4}}})
    assert s._extent(s.doc, layer(s, "a")) == small  # in the layer's own space
    s.apply({"op": "set_mask_props", "id": "a", "props": {"invert": True}})
    assert s._extent(s.doc, layer(s, "a")) == canvas
    s.apply({"op": "set_mask_props", "id": "a", "props": {"invert": False, "linked": False}})
    assert s._extent(s.doc, layer(s, "a")) == canvas  # a mask that stays put is no part of the layer


def test_the_history_says_which_steps_change_the_layers(s):
    """What is done right after an undo of one waits for the layers it leaves; after any other it does not."""
    s.apply({"op": "set_layer", "id": "a", "props": {"opacity": 0.5}})
    s.apply({"op": "paint", "id": "p", "on": "layer", "points": [[0.0, 0.0]], "size": 0.2, "opacity": 1.0, "erase": False})
    group(s, "p", "q")
    s.apply({"op": "transform_layers", "ids": ["g"], "move": [0.1, 0]})
    s.apply({"op": "move_layers", "ids": ["p"], "above": "g"})
    s.apply({"op": "merge_layers", "ids": ["a", "b"]})
    s.apply({"op": "remove_layer", "id": "t"})
    assert [bool(row.get("regroups")) for row in s.history()[0]][-7:] == [False, False, True, False, True, True, True]
