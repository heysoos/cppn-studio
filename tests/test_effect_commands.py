import dataclasses
import json
import math
import warnings

import pytest
import torch

from cppn_studio.document.model import (
    Canvas,
    CPPNLayer,
    Document,
    Effect,
    FillLayer,
    ImageLayer,
    NetworkSpec,
    Transform,
    TrainSpec,
)
from cppn_studio.document.serialize import DocumentError, doc_from_json, doc_to_json, validate
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, resolve
from cppn_studio.net.coords import Region


def _doc(**layer_fields) -> Document:
    net = NetworkSpec(widths=[4], z_dim=2)
    layer = CPPNLayer(id="a", name="A", net=net, z=[0.0, 0.0], **layer_fields)
    return Document(canvas=Canvas(width_px=64, height_px=64), layers=[layer])


def test_effects_round_trip():
    effects = [Effect(id="e1", kind="blur", params={"radius": 0.03}), Effect(id="e2", kind="blur", enabled=False)]
    doc = _doc(effects=effects, effects_on=False)
    back = doc_from_json(doc_to_json(doc))
    assert back == doc
    assert back.layers[0].effects == effects and back.layers[0].effects_on is False


def test_every_layer_kind_carries_effects():
    for layer in (ImageLayer(id="i", name="I", asset="x"), FillLayer(id="f", name="F")):
        layer.effects = [Effect(id="e", kind="blur")]
        doc = Document(canvas=Canvas(width_px=8, height_px=8), layers=[layer])
        assert doc_from_json(doc_to_json(doc)) == doc


def test_old_file_has_no_effects():
    doc = _doc(train=TrainSpec())
    data = json.loads(doc_to_json(doc))
    for layer in data["layers"]:
        del layer["effects"], layer["effects_on"]
        del layer["train"]["through_effects"]
    back = doc_from_json(json.dumps(data))
    assert back.layers[0].effects == [] and back.layers[0].effects_on is True
    assert back.layers[0].train.through_effects is True


def test_unknown_kind_kept():
    doc = _doc(effects=[Effect(id="z", kind="from_the_future", params={"x": 1})])
    back = doc_from_json(doc_to_json(doc))
    validate(back)
    assert doc_to_json(back) == doc_to_json(doc)
    space = Space(Region(-1, -1, 1, 1, 8, 8), Transform())
    x = torch.rand(8, 8, 4)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = registry.apply_stack(x, registry.active_effects(back.layers[0]) * 2, space)
    assert torch.equal(out, x) and len(w) == 1


def test_missing_params_take_defaults():
    mod = registry.effects()["blur"]
    space = Space(Region(-1, -1, 1, 1, 8, 8), Transform())
    out = resolve(mod.SPEC, {}, space)
    assert out["radius"] == pytest.approx(space.px(0.01))


def test_active_effects():
    on, off = Effect(id="a", kind="blur"), Effect(id="b", kind="blur", enabled=False)
    layer = _doc(effects=[on, off]).layers[0]
    assert registry.active_effects(layer) == [on]
    layer.effects_on = False
    assert registry.active_effects(layer) == []


def test_stack_reach_clamps_to_the_param_range():
    e = Effect(id="a", kind="blur", params={"radius": 5.0})
    assert registry.stack_reach([e]) == pytest.approx(3 * 0.1)


@pytest.mark.parametrize(
    "effects",
    [
        [Effect(id="a", kind="blur"), Effect(id="a", kind="blur")],
        [Effect(id="a", kind="blur", params=[1])],
        [Effect(id="", kind="blur")],
    ],
)
def test_validate_rejects(effects):
    with pytest.raises(DocumentError):
        validate(_doc(effects=effects))


def test_validate_accepts_good_effects():
    validate(_doc(effects=[Effect(id="a", kind="blur"), Effect(id="b", kind="blur")]))


def test_effect_with_extra_keys_loads():
    data = json.loads(doc_to_json(_doc(effects=[Effect(id="a", kind="blur")])))
    data["layers"][0]["effects"][0]["from_the_future"] = 1
    back = doc_from_json(json.dumps(data))
    assert back.layers[0].effects == [Effect(id="a", kind="blur")]


@pytest.mark.parametrize("bad", ["x", ["x"], [3]])
def test_bad_effects_entry_is_a_document_error(bad):
    data = json.loads(doc_to_json(_doc()))
    data["layers"][0]["effects"] = bad
    with pytest.raises(DocumentError):
        doc_from_json(json.dumps(data))


# ------------------------------------------------------------------ commands

from cppn_studio.app.session import CommandError, Session, render_key


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.new_history()
    return s


def _layer(s):
    return s.doc.layers[0]


def _add(s, kind="blur", **kw):
    return s.apply({"op": "add_effect", "id": _layer(s).id, "kind": kind, **kw})


def test_add_effect_then_undo(session):
    fx_id = _add(session, params={"radius": 0.02})
    assert fx_id.startswith("fx-") and len(fx_id) == 9
    assert _layer(session).effects == [Effect(id=fx_id, kind="blur", params={"radius": 0.02})]
    assert session.state()["undo"]["undoLabel"] == "Add " + registry.effects()["blur"].SPEC.label
    assert session.undo() and _layer(session).effects == []


def test_add_effect_at_a_position(session):
    a, b = _add(session), _add(session)
    c = _add(session, at=0)
    assert [e.id for e in _layer(session).effects] == [c, a, b]


def test_unknown_kind_cannot_be_added(session):
    with pytest.raises(CommandError, match="unknown effect nope"):
        _add(session, kind="nope")
    assert _layer(session).effects == []


def test_set_effect_merges_params_then_enabled(session):
    fx = _add(session, params={"radius": 0.02})
    lid = _layer(session).id
    session.apply({"op": "set_effect", "id": lid, "effect": fx, "props": {"params": {"extra": 1}}})
    assert _layer(session).effects[0].params == {"radius": 0.02, "extra": 1}
    session.apply({"op": "set_effect", "id": lid, "effect": fx, "props": {"enabled": False}})
    assert _layer(session).effects[0].enabled is False
    assert _layer(session).effects[0].params == {"radius": 0.02, "extra": 1}
    with pytest.raises(CommandError):
        session.apply({"op": "set_effect", "id": lid, "effect": fx, "props": {"colour": 1}})
    with pytest.raises(CommandError):
        session.apply({"op": "set_effect", "id": lid, "effect": "fx-nope", "props": {"enabled": True}})


def test_move_effect_to_a_final_index(session):
    a, b, c = _add(session), _add(session), _add(session)
    session.apply({"op": "move_effect", "id": _layer(session).id, "effect": a, "to": 2})
    assert [e.id for e in _layer(session).effects] == [b, c, a]
    with pytest.raises(CommandError):
        session.apply({"op": "move_effect", "id": _layer(session).id, "effect": a, "to": 3})


def test_remove_effect(session):
    a, b = _add(session), _add(session)
    session.apply({"op": "remove_effect", "id": _layer(session).id, "effect": a})
    assert [e.id for e in _layer(session).effects] == [b]
    assert session.undo() and [e.id for e in _layer(session).effects] == [a, b]


def test_unknown_kinds_can_still_be_edited(session):
    lid = _layer(session).id
    _layer(session).effects.append(Effect(id="fx-old", kind="from_the_future"))
    session.doc = doc_from_json(doc_to_json(session.doc))
    session.apply({"op": "set_effect", "id": lid, "effect": "fx-old", "props": {"enabled": False}})
    assert session.state()["undo"]["undoLabel"] == "from_the_future settings"
    session.apply({"op": "remove_effect", "id": lid, "effect": "fx-old"})
    assert _layer(session).effects == []


def test_effects_on_is_a_layer_property(session):
    session.apply({"op": "set_layer", "id": _layer(session).id, "props": {"effects_on": False}})
    assert _layer(session).effects_on is False
    assert session.state()["undo"]["undoLabel"] == "Effects on/off"


def test_effect_commands_leave_the_render_key_alone(session):
    layer = _layer(session)
    key = render_key(layer, 0, session.doc.canvas)
    fx = _add(session)
    session.apply({"op": "set_effect", "id": layer.id, "effect": fx, "props": {"params": {"radius": 0.05}}})
    session.apply({"op": "set_layer", "id": layer.id, "props": {"effects_on": False}})
    _add(session)
    session.apply({"op": "move_effect", "id": layer.id, "effect": fx, "to": 1})
    session.apply({"op": "remove_effect", "id": layer.id, "effect": fx})
    assert render_key(_layer(session), 0, session.doc.canvas) == key


def test_a_gesture_of_set_effect_is_one_undo_step(session):
    fx = _add(session)
    lid = _layer(session).id
    for r in (0.02, 0.03, 0.04):
        session.apply({"op": "set_effect", "id": lid, "effect": fx, "props": {"params": {"radius": r}}}, gesture="drag")
    assert _layer(session).effects[0].params == {"radius": 0.04}
    assert session.undo() and _layer(session).effects[0].params == {}
    assert session.undo() and _layer(session).effects == []


# ------------------------------------------------------------------ examples

EXAMPLE_KINDS = ["colour_to_alpha", "choke", "threshold", "mirror"]


@pytest.mark.parametrize("kind", EXAMPLE_KINDS)
def test_catalogue_marks_examples(kind):
    assert {c["kind"]: c["example"] for c in registry.catalogue()}[kind] is True


@pytest.mark.parametrize("kind", EXAMPLE_KINDS)
def test_example_adds_layers_and_one_undo_removes_them(session, kind):
    before = [l.id for l in session.doc.layers]
    layer_id = session.place_example(kind)
    added = [l for l in session.doc.layers if l.id not in before]
    label = registry.effects()[kind].SPEC.label
    assert len(added) >= 2 and all(l.name.startswith(f"{label} example: ") for l in added)
    owner = next(l for l in session.doc.layers if l.id == layer_id)
    assert any(e.kind == kind for e in owner.effects)
    assert session.undo()
    assert [l.id for l in session.doc.layers] == before
    assert session.redo() and len(session.doc.layers) == len(before) + len(added)


def test_example_goes_above_the_given_layer(session):
    bottom = _layer(session).id
    session.apply({"op": "add_cppn"})
    session.place_example("choke", above=bottom)
    names = [l.name for l in session.doc.layers]
    assert session.doc.layers[0].id == bottom
    assert names[1].startswith("Choke / spread example") and names[2].startswith("Choke / spread example")
    assert not names[3].startswith("Choke")


@pytest.mark.parametrize("kind", ["threshold", "mirror"])
def test_training_examples_are_ready_to_start(session, kind):
    layer_id = session.place_example(kind)
    layer = next(l for l in session.doc.layers if l.id == layer_id)
    assert isinstance(layer, CPPNLayer) and any(e.kind == kind for e in layer.effects)
    assert layer.train.through_effects is True
    assert layer.train.objectives and all(o.enabled for o in layer.train.objectives)
    assert any(l.target for l in session.doc.layers if l.id != layer_id)
    session.train_start(layer_id)
    try:
        assert session.train_run(0.5) is not None
    finally:
        session.train_stop()


def test_unknown_example_is_refused(session):
    with pytest.raises(CommandError):
        session.place_example("blur")


@pytest.mark.parametrize("kind", EXAMPLE_KINDS)
def test_examples_never_open_target_images(session, monkeypatch, kind):
    import builtins
    import pathlib

    real_open, real_path_open = builtins.open, pathlib.Path.open

    def guard(path):
        if "target_images" in str(path).replace("\\", "/"):
            raise AssertionError(f"opened {path}")

    def checked_open(file, *a, **k):
        guard(file)
        return real_open(file, *a, **k)

    def checked_path_open(self, *a, **k):
        guard(self)
        return real_path_open(self, *a, **k)

    monkeypatch.setattr(builtins, "open", checked_open)
    monkeypatch.setattr(pathlib.Path, "open", checked_path_open)
    session.place_example(kind)


# ------------------------------------------------------------------ apply effects

from cppn_studio.composite.compositor import layer_rgba
from cppn_studio.net.coords import canvas_region


@pytest.fixture
def small(session):
    """The session on a small canvas, so baking and comparing pictures is cheap."""
    session.apply({"op": "set_canvas", "props": {"width_px": 96, "height_px": 64}})
    session.new_history()
    return session


def _look(s, layer):
    canvas = s.doc.canvas
    region = canvas_region(canvas, canvas.width_px, canvas.height_px)
    return layer_rgba(layer, canvas, region, s.ctx, bake_opacity=False)


def test_apply_effects_bakes_a_blurred_layer(small):
    small.apply({"op": "set_layer", "id": _layer(small).id, "props": {"adjust": {"contrast": 0.3}, "opacity": 0.5}})  # the old command: a Tone curve
    _add(small, params={"radius": 0.03})
    before = _look(small, _layer(small))
    small.apply({"op": "apply_effects", "id": _layer(small).id})
    layer = _layer(small)
    assert isinstance(layer, ImageLayer) and layer.paint
    assert layer.effects == []
    assert layer.opacity == 0.5
    assert (_look(small, layer) - before).abs().max() <= 1 / 255 + 1e-6
    assert small.state()["undo"]["undoLabel"] == "Apply effects"


def test_apply_effects_undo_restores_the_cppn_layer(small):
    _add(small)
    small.apply({"op": "apply_effects", "id": _layer(small).id})
    assert small.undo()
    layer = _layer(small)
    assert isinstance(layer, CPPNLayer) and len(layer.effects) == 1


def test_apply_effects_drops_disabled_effects_too(small):
    on, off = _add(small), _add(small)
    small.apply({"op": "set_effect", "id": _layer(small).id, "effect": off, "props": {"enabled": False}})
    small.apply({"op": "apply_effects", "id": _layer(small).id})
    assert _layer(small).effects == []


def test_apply_effects_works_on_an_image_layer_with_effects(small):
    _add(small)
    small.apply({"op": "apply_effects", "id": _layer(small).id})
    _add(small)
    before = _look(small, _layer(small))
    small.apply({"op": "apply_effects", "id": _layer(small).id})
    assert _layer(small).effects == []
    assert (_look(small, _layer(small)) - before).abs().max() <= 1 / 255 + 1e-6


@pytest.mark.parametrize("setup", ["none", "switched_off", "all_disabled"])
def test_apply_effects_needs_active_effects(session, setup):
    if setup != "none":
        fx = _add(session)
        if setup == "switched_off":
            session.apply({"op": "set_layer", "id": _layer(session).id, "props": {"effects_on": False}})
        else:
            session.apply({"op": "set_effect", "id": _layer(session).id, "effect": fx, "props": {"enabled": False}})
    with pytest.raises(CommandError, match="no effects to apply"):
        session.apply({"op": "apply_effects", "id": _layer(session).id})


def test_rebase_params_maps_sizes_angles_and_points():
    from cppn_studio.effects.registry import rebase_params

    t = Transform(tx=0.5, ty=0.0, rotation=0.4, scale=2.0)
    blur = rebase_params(Effect(id="b", kind="blur", params={"radius": 0.02}), t)
    assert blur.params["radius"] == pytest.approx(0.04) and blur.id == "b"
    mirror = rebase_params(Effect(id="m", kind="mirror", params={"centre": [1.0, 0.0], "angle": 0.5}), t)
    assert mirror.params["angle"] == pytest.approx(0.9)
    assert mirror.params["centre"] == pytest.approx([0.5 + 2 * math.cos(0.4), 2 * math.sin(0.4)])
    # an unset point is the layer's origin, which sits where the transform puts it
    assert rebase_params(Effect(id="m", kind="mirror"), t).params["centre"] == pytest.approx([0.5, 0.0])
    # held to the range afterwards; an unknown kind is left alone
    big = rebase_params(Effect(id="b", kind="blur", params={"radius": 0.9}), t)
    assert big.params["radius"] == registry.effects()["blur"].SPEC.params[0].max
    odd = Effect(id="z", kind="from_the_future", params={"x": 1})
    assert rebase_params(odd, t) == odd


def test_apply_effects_on_a_transformed_layer_looks_the_same(small):
    small.apply({"op": "set_layer", "id": _layer(small).id, "props": {"transform": {"tx": 0.2, "rotation": 0.4, "scale": 1.5}}})
    _add(small, kind="mirror", params={"centre": [0.3, 0.1], "angle": 0.5})
    before = _look(small, _layer(small))
    small.apply({"op": "apply_effects", "id": _layer(small).id})
    assert (_look(small, _layer(small)) - before).abs().max() <= 1 / 255 + 1e-6


# ------------------------------------------------------------------ param values

BAD_PARAMS = [
    ("blur", {"radius": "abc"}),
    ("blur", {"radius": None}),
    ("blur", {"radius": [1, 2]}),
    ("blur", {"radius": True}),
    ("blur", {"radius": float("nan")}),
    ("twirl", {"centre": 5}),
    ("twirl", {"centre": [0.1]}),
    ("twirl", {"centre": [0.1, "x"]}),
    ("edges", {"colour": "red"}),
    ("edges", {"colour": "#12345"}),
    ("edges", {"keep": "nope"}),
    ("threshold", {"channel": 1}),
]


@pytest.mark.parametrize("kind,params", BAD_PARAMS)
def test_add_effect_rejects_bad_values(session, kind, params):
    label = session.state()["undo"]["undoLabel"]
    with pytest.raises(CommandError, match=next(iter(params))):
        _add(session, kind=kind, params=params)
    assert _layer(session).effects == []
    assert session.state()["undo"]["undoLabel"] == label


@pytest.mark.parametrize("kind,params", BAD_PARAMS)
def test_set_effect_rejects_bad_values_without_an_undo_step(session, kind, params):
    fx = _add(session, kind=kind)
    label = session.state()["undo"]["undoLabel"]
    with pytest.raises(CommandError, match=next(iter(params))):
        session.apply({"op": "set_effect", "id": _layer(session).id, "effect": fx, "props": {"params": params}})
    assert _layer(session).effects[0].params == {}
    assert session.state()["undo"]["undoLabel"] == label


@pytest.mark.parametrize("kind,params", BAD_PARAMS)
def test_validate_rejects_bad_values(kind, params):
    with pytest.raises(DocumentError, match=next(iter(params))):
        validate(_doc(effects=[Effect(id="a", kind=kind, params=params)]))


def test_good_values_of_every_kind_are_accepted(session):
    lid = _layer(session).id
    _add(session, kind="edges", params={"colour": "#A0b0C0", "keep": "lines", "strength": 2})
    _add(session, kind="twirl", params={"centre": [0.25, -0.5]})
    _add(session, kind="threshold", params={"channel": "alpha"})
    assert _layer(session).effects[1].params == {"centre": [0.25, -0.5]}
    validate(session.doc)
    assert lid


def test_amounts_are_clamped_and_snapped_on_commands(session):
    fx = _add(session, kind="blur", params={"radius": 5.0})
    assert _layer(session).effects[0].params["radius"] == pytest.approx(0.1)
    session.apply({"op": "set_effect", "id": _layer(session).id, "effect": fx, "props": {"params": {"radius": -1}}})
    assert _layer(session).effects[0].params["radius"] == pytest.approx(0.0)
    _add(session, kind="mirror", params={"segments": 3.4})
    assert _layer(session).effects[1].params["segments"] == 3


def test_in_range_amounts_are_stored_as_given(session):
    _add(session, params={"radius": 0.02})
    assert _layer(session).effects[0].params == {"radius": 0.02}


def test_unknown_param_names_and_kinds_are_left_alone():
    validate(_doc(effects=[Effect(id="a", kind="blur", params={"extra": "anything"}), Effect(id="b", kind="from_the_future", params={"x": "y"})]))


@pytest.mark.parametrize("kind,params", BAD_PARAMS)
def test_a_saved_bad_value_loads_as_the_default_with_a_warning(kind, params):
    data = json.loads(doc_to_json(_doc(effects=[Effect(id="a", kind=kind, params={"extra": 1})])))
    data["layers"][0]["effects"][0]["params"].update(params)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        back = doc_from_json(json.dumps(data))
    validate(back)
    name = next(iter(params))
    spec = {p.name: p for p in registry.effects()[kind].SPEC.params}[name]
    default = list(spec.default) if isinstance(spec.default, tuple) else spec.default
    assert back.layers[0].effects[0].params[name] == default
    assert back.layers[0].effects[0].params["extra"] == 1
    assert any(name in str(x.message) for x in w)
