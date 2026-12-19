"""Settings changed during a training run are logged, so the loss chart can show where."""

import copy

import pytest

from cppn_studio.app.events import changes, describe
from cppn_studio.app.session import Session


def _doc():
    return {
        "canvas": {"width_px": 300, "height_px": 200},
        "layers": [
            {"id": "a", "name": "Layer 1", "target": False, "z": [0.1, 0.2], "net": {"coord_scale": 2.0}, "transform": {"tx": 0}, "mask": None,
             "train": {"lr": 0.001, "sampling": "grid", "objectives": [{"id": "o1", "kind": "image", "source": "vignette", "weight": 1.0, "enabled": True}]}},
            {"id": "t", "name": "Photo", "target": True, "transform": {"tx": 0}},
            {"id": "b", "name": "Other", "target": False, "transform": {"tx": 0}},
        ],
    }


def _changed(edit):
    before = _doc()
    after = copy.deepcopy(before)
    edit(after)
    return changes(before, after, "a")


def test_a_training_setting(monkeypatch):
    (e,) = _changed(lambda d: d["layers"][0]["train"].update(lr=0.0005))
    assert e["kind"] == "train" and e["key"] == "train.lr"
    assert describe(e) == "Learning rate 0.001 → 0.0005"


def test_a_goal_changed_added_removed_and_turned_off():
    (e,) = _changed(lambda d: d["layers"][0]["train"]["objectives"][0].update(weight=2.5))
    assert e["kind"] == "goal" and describe(e) == "Vignette goal: weight 1 → 2.5"
    (e,) = _changed(lambda d: d["layers"][0]["train"]["objectives"][0].update(enabled=False))
    assert describe(e) == "Vignette goal turned off"
    (e,) = _changed(lambda d: d["layers"][0]["train"]["objectives"].append({"id": "o2", "kind": "style", "source": "image", "weight": 1.0, "enabled": True}))
    assert describe(e) == "Style goal added"
    (e,) = _changed(lambda d: d["layers"][0]["train"]["objectives"].clear())
    assert describe(e) == "Vignette goal removed"


def test_the_network_and_placement():
    (e,) = _changed(lambda d: d["layers"][0].update(z=[0.3, 0.2]))
    assert e["kind"] == "network" and describe(e) == "Latent changed"
    (e,) = _changed(lambda d: d["layers"][0]["net"].update(coord_scale=3.0))
    assert e["kind"] == "network" and describe(e) == "Input scale 2 → 3"
    (e,) = _changed(lambda d: d["layers"][0]["transform"].update(tx=0.5))
    assert e["kind"] == "layer" and describe(e) == "Layer moved"


def test_targets_count_and_other_layers_do_not():
    (e,) = _changed(lambda d: d["layers"][1]["transform"].update(tx=0.2))
    assert e["kind"] == "target" and describe(e) == "Target layer Photo changed"
    assert _changed(lambda d: d["layers"][2]["transform"].update(tx=0.2)) == []
    (e,) = _changed(lambda d: d["layers"][2].update(target=True))
    assert e["kind"] == "target" and describe(e) == "Other became a target"


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [8]}})
    s.apply({"op": "set_train", "id": layer, "props": {"objectives": [{"id": "v", "kind": "image", "source": "vignette"}]}})
    return s


def test_changes_are_logged_only_while_a_run_is_going(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"lr": 0.002}})
    assert session.train_history(layer)["events"] == []
    session.train_start(layer)
    session.train_run(0.05, until_step=3)
    session.apply({"op": "set_train", "id": layer, "props": {"lr": 0.004}})
    (e,) = session.train_history(layer)["events"]
    assert e["step"] == session.trainer.step and e["kind"] == "train" and e["text"] == "Learning rate 0.002 → 0.004"


def test_a_drag_is_one_event(session):
    layer = session.doc.layers[0].id
    session.train_start(layer)
    for lr in (0.002, 0.003, 0.005):
        session.apply({"op": "set_train", "id": layer, "props": {"lr": lr}}, "drag-1")
    (e,) = session.train_history(layer)["events"]
    assert e["text"] == "Learning rate 0.001 → 0.005"


def test_starting_over_forgets_the_events(session):
    layer = session.doc.layers[0].id
    session.train_start(layer)
    session.apply({"op": "set_train", "id": layer, "props": {"lr": 0.002}})
    session.train_reset(layer)
    assert session.train_history(layer)["events"] == []


def test_the_log_is_saved_with_the_project_and_read_back(session, tmp_path):
    layer = session.doc.layers[0].id
    session.train_start(layer)
    session.train_run(0.05, until_step=3)
    session.apply({"op": "set_train", "id": layer, "props": {"lr": 0.004}})
    session.train_stop()
    logged = session.train_history(layer)["events"]
    path = session.save(tmp_path / "logged.cppn")
    session.new(300, 200, 300)
    assert session.train_history(session.doc.layers[0].id)["events"] == []
    session.open(path)
    assert session.train_history(layer)["events"] == logged and logged[0]["text"] == "Learning rate 0.001 → 0.004"


def test_the_log_carries_on_when_training_resumes_after_opening(session, tmp_path):
    layer = session.doc.layers[0].id
    session.train_start(layer)
    session.train_run(0.05, until_step=2)
    session.apply({"op": "set_train", "id": layer, "props": {"lr": 0.004}})
    session.train_stop()
    session.open(session.save(tmp_path / "logged.cppn"))
    session.train_start(layer)
    session.apply({"op": "set_train", "id": layer, "props": {"lr": 0.005}})
    assert [e["text"] for e in session.train_history(layer)["events"]] == ["Learning rate 0.001 → 0.004", "Learning rate 0.004 → 0.005"]


def test_learning_rate_edits_are_logged_for_the_chart_ticks(session):
    layer = session.doc.layers[0].id
    session.train_start(layer)
    session.train_run(0.05, until_step=2)
    session.apply({"op": "set_rate", "id": layer, "column": 1, "scale": 0.5})
    session.apply({"op": "reset_rates", "id": layer})
    logged = session.train_history(layer)["events"]
    assert [e["key"] for e in logged] == ["train.rates", "train.rates"]
    assert all(e["step"] == session.trainer.step for e in logged)
