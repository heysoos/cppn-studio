"""Weights drawn group by group (NetworkSpec.init_groups): the inputs, latent, hidden, biases and
readout of a tanh network can each be drawn their own way over the draw that sets them all."""

import copy
import dataclasses
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest
import torch

from cppn_studio.app.session import CommandError, Session
from cppn_studio.document.model import NetworkSpec
from cppn_studio.document.serialize import BIAS_DISTS, GROUP_DISTS, INITS, WEIGHT_GROUPS, NEWEST_SCHEMA, SCHEMA_VERSION, DocumentError, ProjectVersionError, doc_from_json, doc_to_json, validate
from cppn_studio.net.cppn import CPPNNet, _init, build_network, reroll_signature, shape_signature
from cppn_studio.net.groups import _tensors, fill_groups, group_default
from cppn_studio.net.weights import chain

FIXTURES = Path(__file__).parent / "fixtures"
OLD = json.loads((FIXTURES / "draws_0_3_1.json").read_text(encoding="utf-8"))
CASES = [(i, a, f) for i in INITS for a in OLD["arch"] for f in OLD["fourier"]]


def _spec(init="classic", arch="two", fourier="plain", **kw):
    return NetworkSpec(**{"seed": OLD["seed"], "init": init, **OLD["arch"][arch], **OLD["fourier"][fourier], **kw})


def _state(spec):
    return build_network(spec, "cpu").state_dict()


def _group_of(key):
    if key == "inp.weight":
        return "inputs"
    if key == "zin.weight":
        return "latent"
    if key.startswith("hidden."):
        return "biases" if key.endswith("bias") else "hidden"
    return "readout" if key == "readout.weight" else None  # None: the Fourier waves


def _with(spec, **groups):
    return dataclasses.replace(spec, init_groups=fill_groups(spec, groups))


@pytest.mark.skipif(sys.platform != "win32", reason="randn rounds differently per platform build")
@pytest.mark.parametrize("init, arch, fourier", [c for c in CASES if c[0] != "orthogonal"])  # its QR's last bits depend on the thread count
def test_an_unchanged_network_draws_what_it_always_did(init, arch, fourier):
    h = hashlib.sha256()
    for k, v in sorted(_state(_spec(init, arch, fourier)).items()):
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    assert h.hexdigest()[:16] == OLD["hashes"][f"{init}/{arch}/{fourier}"]


@pytest.mark.parametrize("init, arch, fourier", CASES)
def test_an_unchanged_network_is_the_draw_and_nothing_more(init, arch, fourier):
    spec = _spec(init, arch, fourier)
    drawn = CPPNNet(spec)
    _init(drawn, spec)
    state = _state(spec)
    assert all(torch.equal(v, state[k]) for k, v in drawn.state_dict().items())


@pytest.mark.parametrize("init, arch, fourier", CASES)
def test_changing_a_group_leaves_every_other_weight_alone(init, arch, fourier):
    spec = _spec(init, arch, fourier)
    plain = _state(spec)
    for group in WEIGHT_GROUPS:
        changed = _state(_with(spec, **{group: {"dist": "student_t", "spread": 0.7}}))
        assert changed.keys() == plain.keys()
        for key in plain:
            if _group_of(key) == group:
                assert not torch.equal(changed[key], plain[key]), key
            else:
                assert torch.equal(changed[key], plain[key]), (group, key)


def test_a_changed_group_does_not_depend_on_the_others():
    spec = _spec()
    alone = _state(_with(spec, hidden={"dist": "sparse"}))
    both = _state(_with(spec, hidden={"dist": "sparse"}, biases={"spread": 2.0}, inputs={"dist": "normal"}))
    assert torch.equal(alone["hidden.0.weight"], both["hidden.0.weight"])
    deeper = _state(_with(_spec(widths=[128, 12, 4, 4]), hidden={"dist": "sparse"}))
    assert torch.equal(alone["hidden.1.weight"], deeper["hidden.1.weight"])  # nor on the layers after it


def test_the_scales_and_the_seed():
    spec = _with(_spec("normal"), hidden={"spread": 1.0})
    wider = _state(dataclasses.replace(spec, init_weight=4.0))
    assert torch.equal(wider["hidden.0.weight"], _state(spec)["hidden.0.weight"])  # changed: the pad leaves it
    assert torch.allclose(wider["inp.weight"], 2 * _state(spec)["inp.weight"])  # not changed: the pad scales it
    assert not torch.equal(_state(dataclasses.replace(spec, seed=5))["hidden.0.weight"], _state(spec)["hidden.0.weight"])


def test_spread_only_scales_a_group():
    a = _state(_with(_spec(), hidden={"dist": "student_t", "spread": 1.0}))["hidden.0.weight"]
    b = _state(_with(_spec(), hidden={"dist": "student_t", "spread": 3.0}))["hidden.0.weight"]
    assert torch.allclose(b, 3 * a)


@pytest.mark.parametrize("init", INITS)
@pytest.mark.parametrize("fourier", OLD["fourier"])
def test_the_defaults_are_the_draws_own_spreads(init, fourier):
    """A group's default entry says how the draw makes it, so another distribution keeps its spread."""
    spec = _spec(init, fourier=fourier, widths=[256, 256, 256], output="rgb", z_dim=64)
    net = build_network(spec, "cpu")
    if init == "student_t":
        pytest.skip("a heavy tail has no steady standard deviation to measure")
    for group in WEIGHT_GROUPS:
        if init == "sparse" and group == "readout":
            continue  # nine numbers: too few
        e = group_default(spec, group)
        want = got = n = 0
        for t, fan_in, fan_out in _tensors(net, spec, group):
            div = {"none": 1, "in": fan_in, "avg": (fan_in + fan_out) / 2}[e["per"]]
            want += t.numel() * e["spread"] ** 2 / div
            got += (t.detach() ** 2).sum().item()
            n += t.numel()
        assert math.sqrt(got / n) == pytest.approx(math.sqrt(want / n), rel=0.12, abs=1e-9), group


@pytest.mark.parametrize("dist", GROUP_DISTS)
def test_every_distribution_keeps_the_spread_and_has_its_shape(dist):
    spec = _with(_spec(widths=[256, 256, 3]), hidden={"dist": dist, "spread": 0.5, "per": "none", "nu": 30.0, "k": 7})
    w = build_network(spec, "cpu").hidden[0].weight.detach()
    assert w.std().item() == pytest.approx(0.5, rel=0.06)
    if dist == "uniform":
        assert w.abs().max().item() <= 0.5 * math.sqrt(3)
    if dist == "sparse":
        assert ((w != 0).sum(dim=1) == 7).all()
    if dist == "orthogonal":
        assert torch.allclose(w @ w.T, torch.eye(256) * 0.25 * 256, atol=1e-2)


@pytest.mark.parametrize("per, div", [("none", 1), ("in", 64), ("avg", 160)])
def test_the_divisors(per, div):
    spec = _with(_spec(widths=[64, 256, 3]), hidden={"dist": "normal", "spread": 1.0, "per": per}, biases={"dist": "normal", "spread": 1.0, "per": per})
    net = build_network(spec, "cpu")
    assert net.hidden[0].weight.std().item() == pytest.approx(div**-0.5, rel=0.05)
    assert net.hidden[0].bias.std().item() == pytest.approx(div**-0.5, rel=0.2)


def test_a_spread_of_nothing_is_all_zeros():
    net = build_network(_with(_spec(), biases={"spread": 0}), "cpu")
    assert all(torch.count_nonzero(lin.bias) == 0 for lin in net.hidden)


@pytest.mark.parametrize("activation", ["sine", "mfn"])
def test_other_families_draw_as_they_did(activation):
    spec = _spec(activation=activation)
    plain, grouped = _state(spec), _state(_with(spec, inputs={"spread": 3.0}, hidden={"dist": "sparse"}))
    assert all(torch.equal(plain[k], grouped[k]) for k in plain)


def test_a_changed_group_starts_the_network_again():
    spec = _spec("normal")
    for sig in (shape_signature, reroll_signature):
        assert sig(_with(spec, hidden={"spread": 1.0})) != sig(spec)
        assert sig(_with(spec, hidden={"spread": 1.0})) != sig(_with(spec, hidden={"spread": 1.1}))


def test_the_ui_has_the_same_defaults():
    """frontend/src/weights/groups.ts reads the same fixture."""
    for case in json.loads((FIXTURES / "weight_groups.json").read_text(encoding="utf-8")):
        spec = NetworkSpec(**case["net"])
        net = build_network(spec, "cpu")
        for group, want in case["groups"].items():
            assert group_default(spec, group) == {k: v if isinstance(v, str) else pytest.approx(v) for k, v in want.items() if k != "fans"}
            assert [[a, b] for _, a, b in _tensors(net, spec, group)] == want["fans"]


# In the app: commands, undo, files, copies, training, previews.


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [32, 12, 4]}})
    return s


def _set(s, **props):
    return s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": props})


def _weights(s, i=0):
    return {k: v.detach().cpu().clone() for k, v in s.ctx.nets.get(s.doc.layers[i]).state_dict().items()}


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_an_entry_is_filled_in_from_the_draw(session):
    _set(session, init_groups={"hidden": {"dist": "sparse"}})
    assert session.doc.layers[0].net.init_groups == {"hidden": {"dist": "sparse", "spread": 1.0, "per": "none", "nu": 3.0, "k": 3}}
    _set(session, init_groups={"hidden": {"spread": 2.0}})
    assert session.doc.layers[0].net.init_groups["hidden"] == {"dist": "sparse", "spread": 2.0, "per": "none", "nu": 3.0, "k": 3}
    _set(session, init_weight=4.0, init="normal", init_groups={"readout": {"dist": "uniform"}})  # whatever the order
    assert session.doc.layers[0].net.init_groups["readout"]["spread"] == 8.0


def test_a_change_to_one_group_leaves_the_others(session):
    _set(session, init_groups={"hidden": {"dist": "sparse"}, "biases": {"spread": 2.0}})
    before = session.doc.layers[0].net.init_groups
    _set(session, init_groups={"inputs": {"dist": "normal"}})
    after = session.doc.layers[0].net.init_groups
    assert {g: after[g] for g in before} == before and after["inputs"]["dist"] == "normal"
    _set(session, init_groups={"hidden": None})  # one group back to the draw's
    assert list(session.doc.layers[0].net.init_groups) == ["inputs", "biases"]
    _set(session, init_groups={})
    assert list(session.doc.layers[0].net.init_groups) == ["inputs", "biases"]
    _set(session, init_groups=None)  # all of them
    assert session.doc.layers[0].net.init_groups == {}


@pytest.mark.parametrize("init", INITS)
def test_a_group_with_the_draws_own_settings_is_not_changed(session, init):
    _set(session, init=init)
    plain = _weights(session)
    default = {g: group_default(session.doc.layers[0].net, g) for g in WEIGHT_GROUPS}
    for groups in ({g: {} for g in WEIGHT_GROUPS}, default, {"biases": {"k": 9}}, {"hidden": {"nu": 7.0}} if init != "student_t" else {}):
        _set(session, init_groups=groups)
        assert session.doc.layers[0].net.init_groups == {} and _same(_weights(session), plain)
    _set(session, init_groups={"hidden": {"dist": "uniform"}})
    _set(session, init_groups={"hidden": {"dist": default["hidden"]["dist"]}})  # and back
    assert session.doc.layers[0].net.init_groups == {} and _same(_weights(session), plain)


def test_a_heavy_tail_is_finite_at_the_ends_of_its_range():
    for nu in (0.01, 1e6):
        w = _state(_with(_spec(), hidden={"dist": "student_t", "nu": nu}))["hidden.0.weight"]
        assert torch.isfinite(w).all()


def test_only_a_file_with_changed_groups_needs_the_newer_schema(session):
    """0.3.1 reads schema 9 and knows no init_groups: it must open the first file and refuse the second."""
    data = json.loads(doc_to_json(session.doc))
    assert data["schema"] == SCHEMA_VERSION == 9 and "init_groups" not in data["layers"][0]["net"]
    _set(session, init_groups={"hidden": {"dist": "sparse"}})
    text = doc_to_json(session.doc)
    assert json.loads(text)["schema"] == 10 <= NEWEST_SCHEMA and doc_from_json(text) == session.doc
    _set(session, init_groups=None)
    assert json.loads(doc_to_json(session.doc))["schema"] == 9
    with pytest.raises(ProjectVersionError, match="newer"):
        doc_from_json(text.replace('"schema": 10', f'"schema": {NEWEST_SCHEMA + 1}'))


def test_picking_a_draw_sets_every_group_again(session):
    _set(session, init_groups={"hidden": {"dist": "sparse"}})
    _set(session, init_weight=3.0)
    assert session.doc.layers[0].net.init_groups  # the scales leave the changed groups
    _set(session, init="normal")
    assert session.doc.layers[0].net.init_groups == {}


@pytest.mark.parametrize(
    "groups",
    [
        {"middle": {}},
        {"hidden": {"dist": "cauchy"}},
        {"hidden": {"dist": ["normal"]}},
        {"biases": {"dist": "sparse"}},
        {"biases": {"dist": "orthogonal"}},
        {"hidden": {"spread": -1}},
        {"hidden": {"spread": float("nan")}},
        {"hidden": {"spread": "wide"}},
        {"hidden": {"per": "out"}},
        {"hidden": {"nu": 0}},
        {"hidden": {"k": 0}},
        {"hidden": {"k": 2.5}},
        {"hidden": {"width": 2}},
        {"hidden": {"spread": 1e308}},
        {"hidden": {"spread": 10**400}},
        {"hidden": {"dist": "student_t", "nu": 10**400}},
        {"hidden": {"dist": "student_t", "nu": 1e-300}},
        {"hidden": {"dist": "sparse", "k": 10**400}},
        {"hidden": "sparse"},
        ["hidden"],
    ],
    ids=lambda g: str(g)[:60],
)
def test_bad_values_are_refused_and_change_nothing(session, groups):
    before, weights = doc_to_json(session.doc), _weights(session)
    with pytest.raises(CommandError):
        _set(session, init_groups=groups)
    assert doc_to_json(session.doc) == before and _same(_weights(session), weights)


def test_bias_distributions(session):
    for dist in BIAS_DISTS:
        _set(session, init_groups={"biases": {"dist": dist, "spread": 2.0}})
        assert session.doc.layers[0].net.init_groups["biases"]["dist"] == dist


def test_undo_and_redo(session):
    plain = _weights(session)
    _set(session, init_groups={"hidden": {"dist": "sparse"}})
    changed = _weights(session)
    assert not _same(plain, changed)
    session.undo()
    assert _same(_weights(session), plain) and session.doc.layers[0].net.init_groups == {}
    session.redo()
    assert _same(_weights(session), changed) and session.doc.layers[0].net.init_groups


def test_saved_and_opened_again(session, device, tmp_path):
    _set(session, init_groups={"hidden": {"dist": "sparse", "k": 2}, "biases": {"spread": 0.1}})
    path = tmp_path / "g.cppn"
    session.save(path)
    doc = doc_from_json(doc_to_json(session.doc))
    assert doc.layers[0].net == session.doc.layers[0].net
    other = Session(device, tmp_path / "work2", tmp_path / "home2", seed=9)
    other.open(path)
    assert other.doc.layers[0].net.init_groups == session.doc.layers[0].net.init_groups
    assert _same(_weights(other), _weights(session))


def test_a_file_from_before_has_no_changed_groups(session):
    data = json.loads(doc_to_json(session.doc))
    assert "init_groups" not in data["layers"][0]["net"]
    assert doc_from_json(json.dumps(data)).layers[0].net.init_groups == {}


def test_a_file_with_a_bad_group_is_refused(session):
    doc = copy.deepcopy(session.doc)
    doc.layers[0].net.init_groups = {"hidden": {"dist": "sparse"}}  # settings missing
    with pytest.raises(DocumentError):
        validate(doc)


def test_a_copy_keeps_its_groups(session):
    _set(session, init_groups={"hidden": {"dist": "sparse"}})
    session.apply({"op": "duplicate_layer", "id": session.doc.layers[0].id})
    a, b = session.doc.layers
    assert a.net.init_groups == b.net.init_groups and a.net.init_groups is not b.net.init_groups
    assert _same(_weights(session, 0), _weights(session, 1))
    session.apply({"op": "set_net", "id": b.id, "props": {"init_groups": None}})
    kept = next(l for l in session.doc.layers if l.id == a.id)
    assert kept.net.init_groups == a.net.init_groups != {}


def test_a_new_seed_and_a_preset_keep_the_groups(session):
    """As they keep the draw and its scales: a preset says nothing of how weights are drawn."""
    _set(session, init="normal", init_groups={"hidden": {"dist": "sparse"}})
    before = _weights(session)
    lid = session.doc.layers[0].id
    session.apply({"op": "reseed", "id": lid, "seed": 99})
    assert session.doc.layers[0].net.init_groups and not torch.equal(_weights(session)["hidden.0.weight"], before["hidden.0.weight"])
    session.presets.save("mine", session.doc.layers[0].net)
    saved = next(p for p in session.presets.list() if p["name"] == "mine")
    assert "init" not in saved["net"] and "init_groups" not in saved["net"]
    session.apply({"op": "apply_preset", "id": lid, "name": "mine", "props": saved["net"]})
    net = session.doc.layers[0].net
    assert net.init == "normal" and net.init_groups["hidden"]["dist"] == "sparse"


def test_a_trained_layer_starts_again_as_with_a_draw(session):
    layer = session.doc.layers[0]
    layer.trained_steps = 50
    with torch.no_grad():
        session.ctx.nets.get(layer).inp.weight.add_(1.0)
    trained = _weights(session)
    _set(session, init_groups={"hidden": {"dist": "sparse"}})
    layer = session.doc.layers[0]
    assert layer.trained_steps == 0
    fresh = build_network(layer.net, "cpu").state_dict()
    assert _same(_weights(session), {k: v.cpu() for k, v in fresh.items()})
    session.undo()
    assert session.doc.layers[0].trained_steps == 50 and _same(_weights(session), trained)
    # and a trained layer that is only reshaped keeps its weights, groups or not
    _set(session, z_dim=session.doc.layers[0].net.z_dim + 1)
    assert session.doc.layers[0].trained_steps == 50


@pytest.mark.parametrize("widths", [[8], [8] * 20, [2048, 16, 3]], ids=["one", "many", "wide"])
def test_shapes(session, widths):
    _set(session, widths=widths, init_groups={g: {"dist": "student_t"} for g in WEIGHT_GROUPS})
    net = session.ctx.nets.get(session.doc.layers[0])
    assert all(torch.isfinite(p).all() for parts, bias in chain(net) for p in [*parts, *([bias] if bias is not None else [])])


@pytest.mark.parametrize("props", [{"init": "normal"}, {"init_groups": {"hidden": {"dist": "sparse"}}}], ids=["draw", "group"])
def test_the_original_a_layer_stays_near_goes_with_its_weights(session, props):
    session.ctx.nets.set_anchor(session.doc.layers[0])
    _set(session, **props)
    assert session.ctx.nets.anchor(session.doc.layers[0]) is None  # taken again when training next starts
    session.ctx.nets.ensure_anchor(session.doc.layers[0])
    assert _same(session.ctx.nets.anchor(session.doc.layers[0]), _weights(session))
