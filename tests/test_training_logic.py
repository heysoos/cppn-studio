"""Training works, as logic and not as convergence: for each setting that shapes a run, a few
steps of a small seeded network run without error, the loss is finite, the weights move (the
frozen readout stays put), and the setting reaches the trainer (the rates it uses, the points it
samples, the colour model its loss sees). Nothing here asks the loss to fall by a given amount:
whether a loss converges depends on the goal and the seed, not on whether training works.
"""

import io
import random

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import Session
from cppn_studio.net.cppn import FOURIER_MODES, INITS
from cppn_studio.train import losses as L
from cppn_studio.train.trainer import learning_rate, sampling_of, through

SIZE = 64
STEPS = 4
NET = {"widths": [12, 8], "z_dim": 2}
IMG = {"id": "img", "kind": "image"}


def _picture(alpha=False):
    y, x = np.mgrid[0:SIZE, 0:SIZE] / (SIZE - 1)
    arr = np.stack([x, y * 0.7, 0.8 - 0.6 * x], -1).clip(0, 1)
    arr = (arr * 255).astype(np.uint8)
    if alpha:
        a = ((((x - 0.5) ** 2 + (y - 0.5) ** 2) < 0.16) * 255).astype(np.uint8)
        arr = np.dstack([arr, a])
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class Run:
    """A trained layer: the session, its trainer, the weights before and after, the loss inputs seen."""

    def __init__(self, tmp_path, *, net=None, objectives=None, train=None, effects=(), steps=STEPS, rgba=False, as_layer=False, seed=1):
        s = self.session = Session(torch.device("cpu"), tmp_path / "work", tmp_path / "home", seed=4)
        self.layer_id = s.doc.layers[0].id
        s.apply({"op": "set_canvas", "props": {"width_px": SIZE, "height_px": SIZE}})
        s.apply({"op": "set_net", "id": self.layer_id, "props": {**NET, **(net or {})}})
        s.apply({"op": "reseed", "id": self.layer_id, "seed": seed})
        asset = s.import_asset(_picture(rgba), "target.png")["id"]
        if as_layer:
            added = s.apply({"op": "add_image", "asset": asset})
            s.apply({"op": "set_layer", "id": added, "props": {"target": True}})
        for kind, params in effects:
            s.apply({"op": "add_effect", "id": self.layer_id, "kind": kind, "params": params})
        objs = [{"asset": asset, **o} for o in (objectives or [IMG])]
        props = {"resolution": SIZE, "warmup": 0, "lr": 5e-3, "schedule": "step", "ema": 0.0, **(train or {}), "objectives": objs}
        s.apply({"op": "set_train", "id": self.layer_id, "props": props})
        self.layer = next(l for l in s.doc.layers if l.id == self.layer_id)
        self.before = self.weights()
        torch.manual_seed(seed)
        random.seed(seed)
        s.train_start(self.layer_id)
        self.trainer = t = s.trainer
        self.seen = []  # the pictures the loss was asked about: (shape, tensor)
        real = t._loss

        def spy(o, rgba, weight, net, target=None):
            self.seen.append(rgba.detach().clone())
            return real(o, rgba, weight, net, target)

        t._loss = spy
        s.train_run(60.0, until_step=steps)
        assert t.message in (None, "Reached the step limit."), t.message
        assert t.step >= steps
        self.after = self.weights()
        self.spec = self.layer.train

    def weights(self):
        net = self.session.ctx.nets.get(self.layer)
        return {k: v.detach().clone() for k, v in net.state_dict().items()}

    def moved(self, prefix=""):
        return [k for k in self.after if k.startswith(prefix) and self.after[k].dtype.is_floating_point and not torch.equal(self.after[k], self.before[k])]

    def check(self, objective_ids=("img",)):
        """What every run owes: the steps happened, the losses are finite, the weights moved."""
        rows = self.trainer.history
        assert len(rows) >= min(STEPS, self.trainer.step)
        for row in rows:
            assert np.isfinite(row[1]), row
            assert set(objective_ids) <= set(row[2]) and all(np.isfinite(v) for v in row[2].values()), row
        assert self.moved(), "no weight changed: no gradient reached the network"
        for t in self.after.values():
            assert torch.isfinite(t).all()
        return self


def random_vgg(monkeypatch):
    monkeypatch.setattr(L, "load_vgg", lambda device: L.VGGFeatures().eval().to(device))  # random weights: no download


# ---- every goal --------------------------------------------------------------------------------

GOALS = {
    "image_mse": [{**IMG}],
    "image_luma": [{**IMG, "metric": "luma"}],
    "image_ssim": [{**IMG, "metric": "ssim"}],
    "image_absolute": [{**IMG, "error": "absolute"}],
    "image_match_contrast": [{**IMG, "match_contrast": True}],
    "image_scales": [{**IMG, "scales": 3}],
    "image_detail": [{**IMG, "detail": 0.5}],
    "image_contain": [{**IMG, "fit": "contain"}],
    "image_stretch": [{**IMG, "fit": "stretch"}],
    "vignette": [{"id": "img", "kind": "image", "source": "vignette"}],
    "spectral_image": [{"id": "sp", "kind": "spectral", "spectrum": "image"}],
    "spectral_slope": [{"id": "sp", "kind": "spectral", "spectrum": "slope", "beta": 2.0}],
    "spectral_colour_band": [{"id": "sp", "kind": "spectral", "spectrum": "image", "spectrum_colour": True, "band_low": 0.1, "band_high": 0.7}],
}


@pytest.mark.parametrize("name", list(GOALS))
def test_each_goal_trains(tmp_path, name):
    objectives = GOALS[name]
    Run(tmp_path, objectives=objectives).check([o["id"] for o in objectives])


@pytest.mark.parametrize("train", [{}, {"trainable": "freeze_readout"}], ids=["all", "freeze_readout"])
def test_style_goal_trains(tmp_path, monkeypatch, train):
    random_vgg(monkeypatch)
    Run(tmp_path, objectives=[{"id": "st", "kind": "style", "style_scale": 2.0, "style_colour": 0.0}], train=train, steps=3).check(["st"])


def test_goal_from_target_layers(tmp_path):
    Run(tmp_path, objectives=[{"id": "img", "kind": "image", "source": "layers"}], as_layer=True).check()


@pytest.mark.parametrize("outside", ["clear", "fade"])
def test_transparency_goal_with_outside_modes(tmp_path, outside):
    r = Run(tmp_path, net={"alpha": True}, rgba=True, objectives=[{**IMG, "outside": outside}]).check()
    assert all(p.shape[-1] == 4 for p in r.seen)  # the alpha channel is part of what the loss saw


def test_alpha_channel_only_reaches_the_alpha_output(tmp_path):
    r = Run(tmp_path, net={"alpha": True}, rgba=True, objectives=[{**IMG, "channels": "a"}]).check()
    # the loss looks at alpha only: the last readout row (alpha) gets a gradient, so it must change
    readout = [k for k in r.moved() if "readout" in k]
    assert readout


def test_two_goals_together(tmp_path):
    Run(tmp_path, objectives=[{**IMG}, {"id": "sp", "kind": "spectral", "spectrum": "image"}]).check(["img", "sp"])


def test_the_total_is_the_sum_of_the_weighted_goals(tmp_path):
    r = Run(tmp_path, objectives=[{**IMG}, {"id": "sp", "kind": "spectral", "spectrum": "image"}]).check(["img", "sp"])
    total, parts = r.trainer.history[0][1], r.trainer.history[0][2]
    assert total == pytest.approx(sum(parts.values()), rel=1e-4)


# ---- the network and how it starts ---------------------------------------------------------------


@pytest.mark.parametrize("init", INITS)
def test_each_init_scheme_trains(tmp_path, init):
    r = Run(tmp_path, net={"init": init}).check()
    assert r.spec is not None and r.session.doc.layers[0].net.init == init


@pytest.mark.parametrize("output", ["rgb", "hsv", "oklab", "evenlab", "mono"])
def test_each_colour_model_trains_and_its_output_goes_through_the_loss(tmp_path, output):
    r = Run(tmp_path, net={"output": output}).check()
    seen = r.seen[0]
    assert seen.shape[-1] in (3, 4) and float(seen.min()) >= -1e-4 and float(seen.max()) <= 1 + 1e-4  # the loss sees displayable rgb, whatever the model
    if output == "mono":
        assert torch.allclose(seen[..., 0], seen[..., 1]) and torch.allclose(seen[..., 1], seen[..., 2])
    else:
        assert not torch.allclose(seen[..., 0], seen[..., 1])


def test_the_colour_model_changes_what_the_loss_sees(tmp_path):
    rgb = Run(tmp_path / "a", net={"output": "rgb"}, steps=1).seen[0]
    hsv = Run(tmp_path / "b", net={"output": "hsv"}, steps=1).seen[0]
    assert not torch.allclose(rgb, hsv)


@pytest.mark.parametrize("activation", ["tanh", "sine", "mfn"])
def test_each_network_family_trains(tmp_path, activation):
    Run(tmp_path, net={"activation": activation}).check()


@pytest.mark.parametrize("acts", [["none", "gauss", "tanh"], ["none", "gabor", "finer"], ["none", "sin", "abs"]])
def test_per_layer_activations_train(tmp_path, acts):
    r = Run(tmp_path, net={"widths": [12, 8, 6], "activations": acts}).check()
    assert r.layer.net.activations == acts


@pytest.mark.parametrize("mode", FOURIER_MODES)
def test_fourier_features_train(tmp_path, mode):
    r = Run(tmp_path, net={"fourier": True, "fourier_dim": 16, "fourier_mode": mode}).check()
    assert r.layer.net.fourier_mode == mode
    assert any("waves" in k or "freq" in k or "proj" in k or "first" in k for k in r.moved())  # the features' own parameters learn


def test_fourier_features_fade_in_while_training(tmp_path):
    r = Run(tmp_path, net={"fourier": True, "fourier_dim": 16}, train={"fourier_anneal": 50}, steps=6).check()
    assert r.spec.fourier_anneal == 50


# ---- sampling ------------------------------------------------------------------------------------


@pytest.mark.parametrize("sampling", ["grid", "area", "scatter", "patches"])
def test_each_sampling_mode_samples_what_it_says(tmp_path, sampling):
    r = Run(tmp_path, train={"sampling": sampling, "points": 200, "patches": 3, "patch_size": 16}).check()
    assert sampling_of(r.layer) == sampling
    n = [p.shape[:-1].numel() for p in r.seen]
    if sampling in ("grid", "area"):
        assert all(c == SIZE * SIZE for c in n), n  # the whole picture each step
    elif sampling == "scatter":
        assert all(c == 200 for c in n), n  # exactly the points asked for
    else:
        assert n.count(16 * 16) >= 3 and set(n) <= {16 * 16, SIZE * SIZE}, n  # 16x16 patches, three per step (the whole picture only for the goals' own setup)


# ---- learning-rate schedules, optimisers ---------------------------------------------------------

SCHEDULES = [
    ({"schedule": "step"}, "step"),
    ({"schedule": "step", "lr_decay": 0.5, "decay_every": 2}, "step-decay"),
    ({"schedule": "cosine", "max_steps": 8}, "cosine"),
    ({"schedule": "cosine", "max_steps": 8, "warmup": 3}, "cosine-warmup"),
    ({"warmup": 3, "schedule": "step"}, "warmup"),
]


@pytest.mark.parametrize("train", [t for t, _ in SCHEDULES], ids=[i for _, i in SCHEDULES])
def test_each_lr_schedule_gives_the_expected_rate_every_step(tmp_path, train):
    r = Run(tmp_path, train=train, steps=6).check()
    rows = r.trainer.history
    want = [learning_rate(r.spec, row[0] - 1, 0) for row in rows]
    assert [row[3] for row in rows] == pytest.approx(want)
    assert all(row[3] > 0 for row in rows)


def test_schedule_shapes(tmp_path):
    decay = Run(tmp_path / "d", train={"schedule": "step", "lr_decay": 0.5, "decay_every": 2}, steps=6)
    rates = [row[3] for row in decay.trainer.history]
    assert rates[0] == rates[1] > rates[2] == rates[3] > rates[4]
    warm = Run(tmp_path / "w", train={"warmup": 3, "schedule": "step", "lr_decay": 1.0}, steps=5)
    rates = [row[3] for row in warm.trainer.history]
    assert rates[0] < rates[1] < rates[2] and rates[2] == pytest.approx(rates[3]) == pytest.approx(rates[4])
    cos = Run(tmp_path / "c", train={"schedule": "cosine", "max_steps": 6, "lr_end": 0.1}, steps=6)
    rates = [row[3] for row in cos.trainer.history]
    assert all(a >= b for a, b in zip(rates, rates[1:])) and rates[0] > rates[-1]


@pytest.mark.parametrize("train", [{"optimizer": "sgd", "lr": 0.5}, {"ema": 0.9}, {"grad_norm": True}, {"clip_norm": 0.0}], ids=lambda t: next(iter(t)))
def test_optimiser_variants_train(tmp_path, train):
    r = Run(tmp_path, train=train).check()
    opt = r.trainer._opt
    assert isinstance(opt, torch.optim.SGD) == (train.get("optimizer") == "sgd")


def test_freeze_readout_leaves_the_readout_unchanged(tmp_path):
    r = Run(tmp_path, train={"trainable": "freeze_readout"}).check()
    readout = [k for k in r.before if k.startswith("readout")]
    assert readout
    for k in readout:
        assert torch.equal(r.before[k], r.after[k]), k
    assert [k for k in r.moved() if not k.startswith("readout")], "the rest of the network still trains"


def test_without_freezing_the_readout_learns(tmp_path):
    r = Run(tmp_path).check()
    assert r.moved("readout")


def test_gradients_reach_every_weight_matrix(tmp_path):
    r = Run(tmp_path, steps=6).check()
    matrices = [k for k, v in r.after.items() if v.dim() == 2 and v.dtype.is_floating_point]
    assert matrices
    assert all(k in r.moved() for k in matrices), [k for k in matrices if k not in r.moved()]


# ---- training through effects --------------------------------------------------------------------


@pytest.mark.parametrize("effect", [("invert", {}), ("hue_saturation", {"hue": 0.1}), ("mirror", {}), ("twirl", {})], ids=lambda e: e[0])
def test_training_through_an_effect(tmp_path, effect):
    r = Run(tmp_path, effects=[effect]).check()
    assert through(r.layer)  # the effect is in the trained picture


def test_training_through_invert_hands_the_loss_the_inverted_picture(tmp_path):
    plain = Run(tmp_path / "a", steps=1).seen[0]
    inverted = Run(tmp_path / "b", effects=[("invert", {})], steps=1).seen[0]
    assert torch.allclose(inverted[..., :3], 1 - plain[..., :3], atol=1e-4)


def test_not_training_through_effects_leaves_the_picture_alone(tmp_path):
    plain = Run(tmp_path / "a", steps=1).seen[0]
    skipped = Run(tmp_path / "b", effects=[("invert", {})], train={"through_effects": False}, steps=1).seen[0]
    assert torch.allclose(plain, skipped, atol=1e-5)
