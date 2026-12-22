"""The Map goal (prototype): each feature reads what it says, the loss follows Invert and Local, and it trains, saves and validates."""

import dataclasses
import json

import pytest
import torch
from test_training_logic import Run

from cppn_studio.document.model import Canvas, CPPNLayer, Document, NetworkSpec, Objective, TrainSpec
from cppn_studio.document.serialize import MAP_FEATURES, doc_from_json, doc_to_json
from cppn_studio.train import maps as M

N = 64
X = (torch.arange(N) + 0.5).expand(N, N) / N
Y = X.T


def grey(y):
    return torch.stack([y, y, y, torch.ones_like(y)], -1)


def goal(**props):
    return Objective(id="m", kind="map", **props)


def test_the_document_and_the_trainer_know_the_same_features():
    assert MAP_FEATURES == M.FEATURES


def test_edges_peak_on_the_step():
    e = M.feature(grey((X > 0.5).float()), "edges")
    assert abs(int(e[32].argmax()) - 31.5) <= 1 and e[32, 5] < 0.01


def test_detail_is_where_the_texture_is():
    d = M.feature(grey(0.5 + 0.4 * torch.sin(X * 150) * (Y > 0.5)), "detail")
    assert d[52].mean() > 10 * d[10].mean()


def test_colour_runs_from_cyan_to_red():
    red, cyan = torch.tensor([[[1.0, 0, 0, 1]]]), torch.tensor([[[0, 1.0, 1, 1]]])
    assert M.feature(red, "colour") == pytest.approx(1) and M.feature(cyan, "colour") == pytest.approx(-1)


@pytest.mark.parametrize("local", [False, True])
def test_the_loss_follows_invert(local):
    pic = grey(0.5 + 0.4 * torch.sin(9 * X) * torch.cos(7 * Y))
    flipped, target = grey(1 - pic[..., 0]), M.target_map(pic, "brightness")
    same, opposite = goal(map_to="brightness", map_local=local), goal(map_to="brightness", map_local=local, map_invert=True)
    assert M.map_loss(pic, target, same) < 0.2 < 1.8 < M.map_loss(flipped, target, same)
    assert M.map_loss(flipped, target, opposite) < 0.2


def test_local_does_not_ask_the_flat_parts_of_the_target():
    target = 0.5 + 0.4 * torch.sin(40 * X) * (Y > 0.5)
    made = target.clone()
    made[:16] = torch.rand(16, N)
    assert M.local_correlation(target, made, 3.0) > 0.95


def test_a_pattern_too_faint_to_see_does_not_count():
    assert M.correlation(X, 0.001 * X) > 0.98 and M.correlation(X, 0.001 * X, floor=0.05) < 0.05


def test_the_empty_parts_of_a_target_count_for_its_opacity_only():
    text = torch.cat([torch.ones(N, N, 3), (X > 0.5).float()[..., None]], -1)
    assert M.target_map(text, "a")["where"] is None and M.target_map(text, "brightness")["where"] is not None
    assert M.target_map(grey(X), "a")["map"].std() > 0.1  # solid everywhere: its brightness


@pytest.mark.parametrize("kind", M.FEATURES)
def test_gradients_are_finite(kind):
    rgba = torch.full((32, 32, 4), 0.5, requires_grad=True)
    M.feature(rgba * torch.rand(32, 32, 4), kind).sum().backward()
    assert torch.isfinite(rgba.grad).all() and rgba.grad.abs().sum() > 0


@pytest.mark.parametrize("props", [{}, {"map_to": "brightness", "map_local": True}, {"map_from": "edges", "map_to": "edges", "map_local": True, "map_invert": True}, {"map_to": "colour"}])
@pytest.mark.parametrize("sampling", ["area", "scatter", "patches"])
def test_it_trains(tmp_path, props, sampling):
    run = Run(tmp_path, objectives=[{"id": "m", "kind": "map", **props}, {"id": "img", "kind": "image", "weight": 0.1}], train={"sampling": sampling})
    run.check(("m", "img"))
    assert run.moved()


def test_opacity_needs_a_layer_with_transparency(tmp_path):
    with pytest.raises(AssertionError, match="set its output to RGBA"):
        Run(tmp_path, objectives=[{"id": "m", "kind": "map", "map_to": "a"}])


def test_it_undoes_and_survives_a_save(tmp_path):
    run = Run(tmp_path, objectives=[{"id": "m", "kind": "map", "map_from": "edges", "map_local": True, "map_size": 0.2}])
    s = run.session
    s.train_stop()
    kept = dataclasses.asdict(run.layer.train.objectives[0])
    s.save(tmp_path / "a.cppn")
    s.apply({"op": "set_train", "id": run.layer_id, "props": {"objectives": [{**kept, "map_invert": True}]}})
    s.undo()
    assert dataclasses.asdict(s.doc.layers[0].train.objectives[0]) == kept
    s.open(tmp_path / "a.cppn")
    assert dataclasses.asdict(s.doc.layers[0].train.objectives[0]) == kept


@pytest.mark.parametrize("props", [{"map_from": "direction"}, {"map_to": "x"}, {"map_invert": 1}, {"map_size": 0.9}])
def test_bad_values_are_refused(tmp_path, props):
    with pytest.raises(Exception, match="map"):
        Run(tmp_path, objectives=[{"id": "m", "kind": "map", **props}])


def test_only_a_file_with_a_map_goal_needs_the_newer_schema():
    """0.3.1 reads schema 9 and knows no map_ settings: it must open a file with other goals and refuse one with a Map goal."""
    doc = Document(canvas=Canvas(64, 64), layers=[CPPNLayer(id="a", name="a", net=NetworkSpec(widths=[4]), z=[0.0] * NetworkSpec(widths=[4]).z_dim, train=TrainSpec())])
    train = doc.layers[0].train

    def saved():
        text = doc_to_json(doc)
        assert doc_from_json(text) == doc
        data = json.loads(text)
        return data["schema"], data["layers"][0]["train"]["objectives"]

    train.objectives = [Objective(id="k", kind="anchor")]
    schema, goals = saved()
    assert schema == 9 and not [f for f in goals[0] if f.startswith("map_")]
    train.objectives.append(goal(source="original"))
    schema, goals = saved()
    assert schema == 13 and "map_from" in goals[1] and "map_from" not in goals[0]
    train.objectives = [Objective(id="k", kind="image", source="original", map_to="edges")]  # was a Map goal: its settings are kept
    schema, goals = saved()
    assert schema == 13 and goals[0]["map_to"] == "edges"
