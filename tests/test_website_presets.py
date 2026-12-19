"""Per-layer activations, and the presets brought over from the website with their weights."""

import json
from pathlib import Path

import pytest
import torch

from cppn_studio.app.presets import PresetStore
from cppn_studio.app.session import CommandError, Session
from cppn_studio.document.model import NetworkSpec
from cppn_studio.document.serialize import doc_from_json, doc_to_json
from cppn_studio.net.cppn import CPPNNet, build_network, load_matching
from cppn_studio.render.layer import build_inputs

REFERENCE = json.loads((Path(__file__).parent / "fixtures" / "website_presets.json").read_text())


def _preset(store, name):
    return next(p for p in store.list() if p["name"] == name)


def test_each_layer_can_have_its_own_activation():
    spec = NetworkSpec(widths=[5, 4], activations=["sin", "abs"], inputs=["x", "y"], z_dim=3, seed=2)
    net = build_network(spec, "cpu")
    inputs, z = torch.randn(6, 2), torch.randn(3)
    h0 = torch.sin(inputs @ net.inp.weight.T + net.zin.weight @ z)
    h1 = torch.abs(h0 @ net.hidden[0].weight.T + net.hidden[0].bias)
    assert torch.allclose(net(inputs, z), torch.sigmoid(h1 @ net.readout.weight.T), atol=1e-6)


def test_layers_without_a_stated_activation_behave_as_before():
    plain = NetworkSpec(widths=[5, 4, 3], inputs=["x", "y"], z_dim=3, seed=2)
    stated = NetworkSpec(widths=[5, 4, 3], activations=["none"], inputs=["x", "y"], z_dim=3, seed=2)
    inputs, z = torch.randn(6, 2), torch.randn(3)
    assert torch.equal(build_network(plain, "cpu")(inputs, z), build_network(stated, "cpu")(inputs, z))


def test_changing_an_activation_keeps_the_weights(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer_id = s.doc.layers[0].id
    s.apply({"op": "set_net", "id": layer_id, "props": {"widths": [8, 4]}})
    before = {k: v.clone() for k, v in s.ctx.nets.get(s.doc.layers[0]).state_dict().items()}
    s.apply({"op": "set_net", "id": layer_id, "props": {"activations": ["sin", "cos"]}})
    after = s.ctx.nets.get(s.doc.layers[0]).state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert doc_from_json(doc_to_json(s.doc)).layers[0].net.activations == ["sin", "cos"]
    with pytest.raises(CommandError):
        s.apply({"op": "set_net", "id": layer_id, "props": {"activations": ["relu"]}})


def test_website_presets_are_listed_first_with_recipe_and_latent(tmp_path):
    presets = PresetStore(tmp_path).list()
    assert [p["name"] for p in presets[:2]] == ["Soft Colors", "Roses"] and len(REFERENCE) == 21
    soft = presets[0]
    assert soft["builtin"] and soft["weights"] is True and len(soft["z"]) == 16
    assert soft["net"]["widths"] == [128, 12, 4] and soft["net"]["activations"] == ["tanh", "tanh", "tanh"]
    assert "default" in [p["name"] for p in presets]


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_website_preset_paints_the_colours_the_website_does(name, tmp_path):
    store = PresetStore(tmp_path)
    preset = _preset(store, name)
    spec = NetworkSpec(**{**preset["net"], "seed": 0})
    net = CPPNNet(spec)
    assert load_matching(net, store.weights(name)) == len(net.state_dict())
    # in double precision, as the reference was computed: the deepest presets amplify rounding
    points = torch.tensor(REFERENCE[name], dtype=torch.float64)
    with torch.no_grad():
        out = net.double()(build_inputs(spec, points[:, :2], None, 1.0, 0.01), torch.tensor(preset["z"], dtype=torch.float64))
    assert torch.allclose(out, points[:, 2:], atol=1e-5)


def test_applying_a_preset_loads_its_weights_as_one_undo_step(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer_id = s.doc.layers[0].id
    s.apply({"op": "set_net", "id": layer_id, "props": {"widths": [8, 4], "output": "hsv"}})
    seeded = s.ctx.nets.get(s.doc.layers[0]).state_dict()["readout.weight"].clone()
    preset = _preset(s.presets, "Acid Moire")
    s.apply({"op": "apply_preset", "id": layer_id, "name": "Acid Moire", "props": {**preset["net"], "output": "rgb"}, "z": preset["z"]})

    layer = s.doc.layers[0]
    assert layer.net.widths == [2, 7, 5] and layer.net.output == "rgb" and layer.z == pytest.approx(preset["z"])
    want = s.presets.weights("Acid Moire")
    have = s.ctx.nets.get(layer).state_dict()
    assert all(torch.equal(have[k].cpu(), want[k]) for k in want)
    assert s.state()["undo"]["undoLabel"] == "Preset: Acid Moire"

    s.undo()
    assert s.doc.layers[0].net.widths == [8, 4] and s.doc.layers[0].net.output == "hsv"
    assert torch.equal(s.ctx.nets.get(s.doc.layers[0]).state_dict()["readout.weight"], seeded)
    s.redo()
    assert torch.equal(s.ctx.nets.get(s.doc.layers[0]).state_dict()["hidden.0.weight"].cpu(), want["hidden.0.weight"])


def test_a_preset_applied_again_replaces_trained_weights(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer_id = s.doc.layers[0].id
    preset = _preset(s.presets, "Acid Moire")
    cmd = {"op": "apply_preset", "id": layer_id, "name": "Acid Moire", "props": preset["net"], "z": preset["z"]}
    s.apply(cmd)
    net = s.ctx.nets.get(s.doc.layers[0])
    with torch.no_grad():
        net.readout.weight.add_(1.0)
    s.apply(cmd)  # same shape as before: the weights must still be put back
    assert torch.equal(s.ctx.nets.get(s.doc.layers[0]).state_dict()["readout.weight"].cpu(), s.presets.weights("Acid Moire")["readout.weight"])


def test_a_preset_whose_inputs_were_changed_keeps_the_weights_that_still_fit(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    preset = _preset(s.presets, "Acid Moire")
    props = {**preset["net"], "inputs": ["x", "y", "r", "sin(3*x)"]}  # as a locked input list would leave it
    s.apply({"op": "apply_preset", "id": s.doc.layers[0].id, "name": "Acid Moire", "props": props, "z": preset["z"]})
    have, want = s.ctx.nets.get(s.doc.layers[0]).state_dict(), s.presets.weights("Acid Moire")
    assert have["inp.weight"].shape == (2, 4)
    assert torch.equal(have["hidden.0.weight"].cpu(), want["hidden.0.weight"]) and torch.equal(have["zin.weight"].cpu(), want["zin.weight"])
