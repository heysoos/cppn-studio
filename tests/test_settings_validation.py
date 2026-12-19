"""Settings the engine refuses: one table for each way they can arrive.

A command (`set_train`) is refused and leaves the document alone; a document (loaded or built) fails
`validate`. The goals' own values are in test_texture_goals; drawn patches in test_patches."""

import pytest

from cppn_studio.app.session import CommandError, Session
from cppn_studio.document.serialize import DocumentError, validate
from cppn_studio.document.model import Objective
from cppn_studio.factory import random_document
from test_train_model import _doc_with_training

SET_TRAIN_REFUSED = (
    [{"patches": 0}, {"patches": 65}, {"patches": 2.5}, {"patch_size": 8}, {"patch_size": 300}, {"patch_min": 0.0}, {"patch_max": 1.5}, {"patch_min": 0.5, "patch_max": 0.2}, {"patch_zoom": 4.0}]  # patches
    + [{"sampling": "random"}, {"emphasis": 1.5}, {"emphasis": -0.1}, {"points": -5}, {"points": 10_000_000}, {"points": 2.5}]  # sampling
    + [{"ema": e} for e in [-0.1, 1.0]]  # smoothing
)


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [32, 16], "z_dim": 4}})
    s.new_history()
    return s


@pytest.mark.parametrize("props", SET_TRAIN_REFUSED, ids=lambda p: ",".join(f"{k}={v}" for k, v in p.items()))
def test_set_train_refuses_bad_settings_and_changes_nothing(session, props):
    before = session.state()
    with pytest.raises(CommandError):
        session.apply({"op": "set_train", "id": session.doc.layers[0].id, "props": props})
    assert session.state() == before


TRAIN_SPEC_REFUSED = (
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
    ]  # the training settings and goals
    + [{"warmup": -1}, {"warmup": 1.5}, {"schedule": "plateau"}, {"lr_end": 1.5}, {"lr_end": -0.1}, {"clip_norm": -1}, {"clip_norm": float("nan")}, {"first_lr": 0}, {"first_lr": 20}]  # the schedule
)


@pytest.mark.parametrize("change", TRAIN_SPEC_REFUSED, ids=lambda c: ",".join(f"{k}={str(v)[:30]}" for k, v in c.items()))
def test_validate_refuses_bad_training_settings(change):
    doc = _doc_with_training()
    spec = doc.layers[0].train
    for key, value in change.items():
        setattr(spec, key, [Objective(**o) for o in value] if key == "objectives" else value)
    with pytest.raises(DocumentError, match="train"):
        validate(doc)


@pytest.mark.parametrize("change", [{"init": "glorious"}, {"init_weight": 0.0}, {"init_bias": -1.0}, {"init_nu": 0.0}, {"init_k": 0}, {"init_weight": float("nan")}], ids=lambda c: ",".join(f"{k}={v}" for k, v in c.items()))
def test_validate_refuses_bad_init_settings(change):
    doc = random_document(64, 64, 1, 1)
    for key, value in change.items():
        setattr(doc.layers[0].net, key, value)
    with pytest.raises(DocumentError):
        validate(doc)
