"""The colour settings as three effects: Tone curve, Hue / saturation and Invert.

Older documents (and older commands) carried them as a layer's `adjust`; they now load and apply
as effects at the start of the chain, and the layer looks the same.
"""

import copy
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.blend import lum
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.serialize import DocumentError, doc_from_json, doc_to_json, validate
from cppn_studio.effects import registry
from cppn_studio.effects.base import resolve
from cppn_studio.net.coords import canvas_region

from test_effects import space_for

FIXTURES = Path(__file__).parent / "fixtures"
T = 1 / 3
LIFT = [[0, 0, T, T, 1, 1], [0.5, 0.75, T, T, 0, 0], [1, 1, T, T, 1, 1]]


def _px(r, g, b, a=1.0) -> torch.Tensor:
    """One straight-alpha pixel as the (1, 1, 4) premultiplied tensor effects take."""
    return torch.tensor([[[r * a, g * a, b * a, a]]], dtype=torch.float32)


def _run(kind: str, pixel: torch.Tensor, **params) -> list[float]:
    """An effect on one pixel; the result as straight alpha [r, g, b, a]."""
    mod = registry.effects()[kind]
    out = mod.apply(pixel, resolve(mod.SPEC, params, space_for()))[0, 0]
    a = out[3].item()
    return [v / a if a > 0 else 0.0 for v in out[:3].tolist()] + [a]


# ------------------------------------------------------------------ the three effects


def test_the_colour_group_holds_the_three():
    kinds = {k: m.SPEC for k, m in registry.effects().items() if m.SPEC.group == "Colour"}
    assert {"tone_curve", "hue_saturation", "invert"} <= set(kinds)  # later colour effects (Levels, ...) join them
    assert all(kinds[k].training == "exact" and kinds[k].local for k in ("tone_curve", "hue_saturation", "invert"))


def test_invert_turns_colours_over_and_keeps_alpha():
    assert _run("invert", _px(0.2, 0.5, 1.0, 0.5)) == pytest.approx([0.8, 0.5, 0.0, 0.5], abs=1e-5)
    assert _run("invert", _px(0.2, 0.5, 1.0), amount=0.5) == pytest.approx([0.5, 0.5, 0.5, 1.0], abs=1e-5)


def test_hue_120_turns_red_into_green():
    assert _run("hue_saturation", _px(1, 0, 0), hue=120.0, saturation=0.0) == pytest.approx([0, 1, 0, 1], abs=1e-5)


def test_hue_leaves_greys_alone():
    assert _run("hue_saturation", _px(0.4, 0.4, 0.4), hue=77.0, saturation=0.0) == pytest.approx([0.4] * 3 + [1], abs=1e-5)


def test_saturation_minus_one_is_grey_and_plus_one_doubles_the_distance():
    x = torch.tensor([0.8, 0.4, 0.1])
    grey = lum(x).item()
    assert _run("hue_saturation", _px(*x.tolist()), hue=0.0, saturation=-1.0)[:3] == pytest.approx([grey] * 3, abs=1e-5)
    x = torch.tensor([0.6, 0.5, 0.4])
    want = (lum(x) + 2 * (x - lum(x))).tolist()
    assert _run("hue_saturation", _px(*x.tolist()), hue=0.0, saturation=1.0)[:3] == pytest.approx(want, abs=1e-5)


def test_an_empty_tone_curve_changes_nothing():
    assert _run("tone_curve", _px(0.3, 0.6, 0.9, 0.7), curves={}) == pytest.approx([0.3, 0.6, 0.9, 0.7], abs=1e-5)


def test_tone_exposure_is_in_stops_and_contrast_pivots_on_mid_grey():
    assert _run("tone_curve", _px(0.25, 0.25, 0.25), curves={"all": {"exposure": 1.0}})[0] == pytest.approx(0.5)
    assert _run("tone_curve", _px(0.75, 0.5, 0.5), curves={"all": {"contrast": 1.0}})[:2] == pytest.approx([1.0, 0.5])
    assert _run("tone_curve", _px(0.9, 0.9, 0.9), curves={"all": {"exposure": 3.0}})[0] == 1.0  # clamped


def test_the_all_curve_bends_every_colour_channel():
    assert _run("tone_curve", _px(0.5, 0.5, 0.5), curves={"all": {"points": LIFT}})[:3] == pytest.approx([0.75] * 3, abs=1e-3)


def test_a_channel_has_its_own_exposure_and_contrast():
    assert _run("tone_curve", _px(0.25, 0.25, 0.25), curves={"r": {"exposure": 1.0}})[:3] == pytest.approx([0.5, 0.25, 0.25], abs=1e-5)
    assert _run("tone_curve", _px(0.75, 0.75, 0.75), curves={"b": {"contrast": 1.0}})[:3] == pytest.approx([0.75, 0.75, 1.0], abs=1e-5)


def test_the_all_curve_comes_before_the_channel_curves():
    out = _run("tone_curve", _px(0.25, 0.25, 0.25), curves={"all": {"exposure": 1.0}, "r": {"points": LIFT}})
    assert out[:3] == pytest.approx([0.75, 0.5, 0.5], abs=1e-3)


def test_the_alpha_curve_bends_transparency_only():
    out = _run("tone_curve", _px(0.5, 0.5, 0.5, 0.5), curves={"a": {"points": LIFT}})
    assert out == pytest.approx([0.5, 0.5, 0.5, 0.75], abs=1e-3)
    assert _run("tone_curve", _px(0.5, 0.5, 0.5, 0.25), curves={"a": {"exposure": 1.0}})[3] == pytest.approx(0.5)


def test_levels_come_before_the_points():
    out = _run("tone_curve", _px(0.25, 0.25, 0.25), curves={"all": {"levels": [0.0, 1.0, 0.5, 0.0, 1.0], "points": LIFT}})
    assert out[:3] == pytest.approx([0.75] * 3, abs=1e-3)


@pytest.mark.parametrize(
    "curves, message",
    [
        ({"x": {}}, "channel"),
        ({"r": {"points": [[0, 0, 0.3, 0.3, 1, 1]]}}, "two points"),
        ({"r": {"points": [[0.5, 0, 0.3, 0.3, 1, 1], [0.4, 1, 0.3, 0.3, 1, 1]]}}, "left to right"),
        ({"r": {"points": [[0, 0, 0.3, 0.3, 1, 1], [1, 2, 0.3, 0.3, 1, 1]]}}, "between 0 and 1"),
        ({"r": {"exposure": float("nan")}}, "finite"),
        ({"r": {"bend": 1}}, "unknown"),
        ({"r": {"levels": [0, 1, 1, 0]}}, "levels"),
        ({"r": {"levels": [0, 0, 1, 0, 1]}}, "grey"),
        ("all", "object"),
    ],
)
def test_bad_curves_are_refused(session, curves, message):
    layer = session.doc.layers[0]
    with pytest.raises(CommandError, match=message):
        session.apply({"op": "add_effect", "id": layer.id, "kind": "tone_curve", "params": {"curves": curves}})
    assert session.doc.layers[0].effects == []


def test_curves_survive_a_save_and_the_all_curve_may_carry_exposure(session):
    layer = session.doc.layers[0]
    curves = {"all": {"exposure": 0.5, "contrast": 0.2}, "b": {"levels": [0.1, 1.5, 0.9, 0.0, 1.0], "points": LIFT}}
    session.apply({"op": "add_effect", "id": layer.id, "kind": "tone_curve", "params": {"curves": curves}})
    back = doc_from_json(doc_to_json(session.doc))
    validate(back)
    assert back.layers[0].effects[0].params["curves"] == curves


# ------------------------------------------------------------------ opening an older document


@pytest.fixture
def session(device, tmp_path):
    return Session(device, tmp_path / "work", tmp_path / "home", seed=4)


def _old() -> dict:
    return json.loads((FIXTURES / "old_colour_doc.json").read_text())


def test_an_old_document_looks_the_same(ctx):
    """old_colour_doc.json was saved, and old_colour_doc.npy rendered, by the version before colour
    settings became effects."""
    doc = doc_from_json(json.dumps(_old()))
    validate(doc)
    with torch.no_grad():
        got = composite_region(doc, canvas_region(doc.canvas), ctx).cpu().numpy()
    want = np.load(FIXTURES / "old_colour_doc.npy")
    assert np.abs(got - want).max() < 2e-4


def test_old_colour_settings_become_effects_at_the_start_in_the_old_order():
    doc = doc_from_json(json.dumps(_old()))
    grad, net, glow, plain = doc.layers
    assert not any(hasattr(l, "adjust") for l in doc.layers)
    assert [e.kind for e in grad.effects] == ["invert", "tone_curve", "hue_saturation", "blur"]
    assert all(e.enabled for e in grad.effects)
    tone = grad.effects[1].params["curves"]
    assert tone["all"]["exposure"] == 0.4 and tone["all"]["contrast"] == 0.3 and tone["all"]["points"]
    assert grad.effects[2].params == {"hue": 40.0, "saturation": 0.4}
    assert plain.effects == []  # default settings add nothing
    assert len({e.id for l in doc.layers for e in l.effects}) == sum(len(l.effects) for l in doc.layers)


def test_colour_settings_on_a_layer_with_its_effects_switched_off_still_show():
    """The old colour settings showed whatever the fx switch said: the switch goes on, and the
    effects that were off stay off, each by its own eye."""
    net = doc_from_json(json.dumps(_old())).layers[1]
    assert net.effects_on is True
    assert [(e.kind, e.enabled) for e in net.effects] == [("hue_saturation", True), ("threshold", False)]


def test_an_old_layer_with_default_colour_settings_is_left_alone():
    data = _old()
    data["layers"][1]["adjust"] = {"exposure": 0, "contrast": 0, "saturation": 0, "hue": 0, "invert": False, "curves": {"r": {}}}
    net = doc_from_json(json.dumps(data)).layers[1]
    assert net.effects_on is False and [e.kind for e in net.effects] == ["threshold"]


def test_a_new_save_has_no_colour_settings():
    data = json.loads(doc_to_json(doc_from_json(json.dumps(_old()))))
    assert all("adjust" not in l for l in data["layers"])


def test_bad_old_colour_settings_are_a_document_error():
    data = _old()
    data["layers"][0]["adjust"]["curves"] = {"x": {}}
    with pytest.raises(DocumentError, match="channel"):
        validate(doc_from_json(json.dumps(data)))


# ------------------------------------------------------------------ the old command, translated


def _set(session, **adjust):
    layer = session.doc.layers[0]
    session.apply({"op": "set_layer", "id": layer.id, "props": {"adjust": adjust}})
    return session.doc.layers[0]


def test_the_old_command_makes_effects_at_the_start_in_the_old_order(session):
    layer = session.doc.layers[0]
    session.apply({"op": "add_effect", "id": layer.id, "kind": "blur"})
    _set(session, hue=30.0)
    _set(session, invert=True)
    layer = _set(session, exposure=0.5, curves={"r": {"points": LIFT}})
    assert [e.kind for e in layer.effects] == ["invert", "tone_curve", "hue_saturation", "blur"]
    assert layer.effects[1].params["curves"] == {"all": {"exposure": 0.5}, "r": {"points": LIFT}}
    assert layer.effects[2].params == {"hue": 30.0, "saturation": 0.0}


def test_the_old_command_edits_the_effect_already_there(session):
    _set(session, saturation=0.5)
    layer = _set(session, hue=-20.0)
    assert [e.kind for e in layer.effects] == ["hue_saturation"]
    assert layer.effects[0].params == {"hue": -20.0, "saturation": 0.5}
    # curves are set whole; the All curve keeps the exposure set apart from them
    _set(session, exposure=1.0, contrast=0.2)
    layer = _set(session, curves={"g": {"levels": [0.0, 1.0, 0.5, 0.0, 1.0]}})
    assert layer.effects[0].params["curves"] == {"all": {"exposure": 1.0, "contrast": 0.2}, "g": {"levels": [0.0, 1.0, 0.5, 0.0, 1.0]}}


def test_the_old_command_back_to_defaults_removes_the_effects(session):
    _set(session, invert=True, hue=10.0, exposure=0.5)
    layer = _set(session, invert=False, hue=0.0, saturation=0.0, exposure=0.0, contrast=0.0, curves={})
    assert layer.effects == []


def test_the_old_command_is_one_undo_step_and_refuses_bad_values(session):
    _set(session, invert=True, hue=10.0)
    assert session.state()["undo"]["undoLabel"] == "Adjust colour"
    session.undo()
    assert session.doc.layers[0].effects == []
    with pytest.raises(CommandError):
        _set(session, hue=float("nan"))
    with pytest.raises(CommandError):
        _set(session, curves={"x": {}})
    with pytest.raises(CommandError):
        _set(session, sparkle=1.0)
    assert session.doc.layers[0].effects == []


def test_the_catalogue_lists_its_groups_in_order_colour_first():
    from cppn_studio.effects.base import GROUPS
    from cppn_studio.effects.registry import catalogue

    groups = [e["group"] for e in catalogue()]
    assert groups[0] == "Colour"
    assert groups == sorted(groups, key=GROUPS.index)
