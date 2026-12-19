import json

import pytest

from cppn_studio.app.session import CommandError, Session, render_key
from cppn_studio.document.model import Objective, TrainSpec
from cppn_studio.document.serialize import SCHEMA_VERSION, DocumentError, doc_from_json, doc_to_json, referenced_assets, validate
from cppn_studio.factory import random_document


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [16, 8], "z_dim": 4}})
    s.new_history()
    return s


def _doc_with_training():
    doc = random_document(60, 40, 1, seed=1, preset="tiny")
    doc.layers[0].train = TrainSpec(
        objectives=[Objective(id="a", kind="image", asset="abc", metric="ssim", weight=2.0), Objective(id="b", kind="spectral", spectrum="slope", beta=1.5)],
        lr=3e-4,
        resolution=128,
    )
    doc.layers[0].trained_steps = 40
    return doc


def test_training_settings_round_trip_through_json():
    doc = _doc_with_training()
    again = doc_from_json(doc_to_json(doc))
    assert again == doc and isinstance(again.layers[0].train.objectives[0], Objective)
    assert json.loads(doc_to_json(doc))["schema"] == SCHEMA_VERSION == 7
    assert referenced_assets(doc) == {"abc"}


def test_a_version_1_document_loads_with_no_training_settings():
    data = json.loads(doc_to_json(random_document(60, 40, 1, seed=1, preset="tiny")))
    data["schema"] = 1
    del data["layers"][0]["train"], data["layers"][0]["trained_steps"]
    layer = doc_from_json(json.dumps(data)).layers[0]
    assert layer.train is None and layer.trained_steps == 0


@pytest.mark.parametrize(
    "change",
    [
        {"lr": 0},
        {"lr": float("nan")},
        {"lr_decay": 1.5},
        {"lr_decay": 0},
        {"resolution": 32},
        {"resolution": 2048},
        {"optimizer": "lbfgs"},
        {"scope": "everything"},
        {"trainable": "none"},
        {"freeze_fraction": 1.5},
        {"z_noise": -1},
        {"preview_every": 0},
        {"objectives": [{"id": "a", "kind": "dream"}]},
        {"objectives": [{"id": "a", "kind": "image"}]},  # needs a target
        {"objectives": [{"id": "a", "kind": "image", "asset": "abc", "metric": "psnr"}]},
        {"objectives": [{"id": "a", "kind": "image", "asset": "abc", "fit": "tile"}]},
        {"objectives": [{"id": "a", "kind": "image", "asset": "abc", "weight": -1}]},
        {"objectives": [{"id": "a", "kind": "style", "asset": "abc", "style_weights": [1, 1]}]},
        {"objectives": [{"id": "a", "kind": "spectral", "spectrum": "image"}]},  # needs a reference
        {"objectives": [{"id": "a", "kind": "text", "prompt": ""}]},
        {"objectives": [{"id": "a", "kind": "text", "prompt": "x", "z_batch": 0}]},
        {"objectives": [{"id": "a", "kind": "spectral", "spectrum": "slope"}, {"id": "a", "kind": "spectral", "spectrum": "slope"}]},
        {"objectives": [{"id": str(i), "kind": "spectral", "spectrum": "slope"} for i in range(17)]},
    ],
)
def test_invalid_training_settings_are_refused(change):
    doc = _doc_with_training()
    spec = doc.layers[0].train
    for key, value in change.items():
        setattr(spec, key, [Objective(**o) for o in value] if key == "objectives" else value)
    with pytest.raises(DocumentError, match="train"):
        validate(doc)


def test_set_train_creates_merges_and_undoes_as_one_step(session):
    layer_id = session.doc.layers[0].id
    key = session.state()["renderKeys"][layer_id]
    session.apply({"op": "set_train", "id": layer_id, "props": {"lr": 5e-4}})
    assert session.doc.layers[0].train.lr == 5e-4 and session.doc.layers[0].train.optimizer == "adam"
    session.apply({"op": "set_train", "id": layer_id, "props": {"objectives": [{"id": "s", "kind": "spectral", "spectrum": "slope", "beta": 1.0}]}})
    spec = session.doc.layers[0].train
    assert spec.lr == 5e-4 and spec.objectives == [Objective(id="s", kind="spectral", spectrum="slope", beta=1.0)]
    assert session.state()["renderKeys"][layer_id] == key  # settings alone never repaint the layer
    assert session.state()["doc"]["layers"][0]["train"]["objectives"][0]["beta"] == 1.0
    session.undo()
    assert session.doc.layers[0].train.objectives == []
    session.undo()
    assert session.doc.layers[0].train is None


def test_set_train_rejects_bad_input_and_missing_targets(session):
    layer_id = session.doc.layers[0].id
    before = session.state()
    for props in ({"lr": -1}, {"speed": 3}, {"objectives": [{"id": "a", "kind": "image", "asset": "not-imported"}]}, {"objectives": [{"kind": "image"}]}):
        with pytest.raises(CommandError):
            session.apply({"op": "set_train", "id": layer_id, "props": props})
    assert session.state() == before


def test_a_new_seed_marks_the_layer_untrained_and_a_new_shape_does_not(session):
    layer = session.doc.layers[0]
    layer.trained_steps = 80
    session.apply({"op": "set_layer", "id": layer.id, "props": {"opacity": 0.5}})
    assert session.doc.layers[0].trained_steps == 80
    session.apply({"op": "set_net", "id": layer.id, "props": {"coord_scale": 3.0}})
    assert session.doc.layers[0].trained_steps == 80  # same network, weights kept
    session.apply({"op": "set_net", "id": layer.id, "props": {"widths": [8, 8]}})
    assert session.doc.layers[0].trained_steps == 80  # reshaped: the weights that fit are kept
    session.apply({"op": "reseed", "id": layer.id, "seed": 9})
    assert session.doc.layers[0].trained_steps == 0
