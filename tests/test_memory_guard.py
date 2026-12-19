"""Training that would not fit in video memory stops at once and says what would fit, instead of
spilling into the computer's own memory, where it crawls (on Windows the driver does that rather
than report that the card is full)."""

import pytest
import torch

from cppn_studio import device as D
from cppn_studio.document.model import Objective
from cppn_studio.train import trainer as T

from test_chunked_steps import _session, _weights


def test_whole_picture_objectives_count_for_their_memory():
    style, image, anchor = Objective(id="s", kind="style"), Objective(id="i", kind="image"), Objective(id="a", kind="anchor")
    assert T.picture_bytes([anchor]) == 0
    assert T.picture_bytes([style]) > 2000  # the feature network's activations, for every pixel of the grid
    assert T.picture_bytes([image, style]) > T.picture_bytes([style]) > T.picture_bytes([image]) > 0


def test_a_step_that_cannot_fit_stops_at_once_and_says_which_resolution_fits(tmp_path, monkeypatch):
    s, layer = _session(torch.device("cpu"), tmp_path, "a", resolution=128)
    spec = s.doc.layers[0].train
    need = T.step_floor(s.doc, s.doc.layers[0], spec.resolution)
    assert need > T.step_floor(s.doc, s.doc.layers[0], spec.resolution // 2)  # less at a lower resolution
    monkeypatch.setattr(T, "room", lambda device: need // 2)
    before = _weights(s).clone()
    s.train_start(layer)
    s.train_run(5.0)
    info = s.trainer.info()
    assert info["status"] == "stopped" and s.trainer.step == 0
    assert torch.equal(_weights(s), before)  # nothing was taken
    assert "video memory" in info["message"] and "resolution" in info["message"].lower()
    fits = info["fitsResolution"]
    assert 64 <= fits < 128 and T.step_floor(s.doc, s.doc.layers[0], fits) <= need // 2
    # and at that resolution it trains
    s.apply({"op": "set_train", "id": layer, "props": {"resolution": fits}})
    s.train_start(layer)
    s.train_run(60.0, until_step=2)
    assert s.trainer.message is None and s.trainer.step == 2


def test_running_out_part_way_stops_with_a_smaller_resolution_to_try(tmp_path, monkeypatch):
    s, layer = _session(torch.device("cpu"), tmp_path, "a", resolution=128)
    net = s.ctx.nets.get(s.doc.layers[0])

    def full(inputs, z):
        raise torch.OutOfMemoryError("simulated")

    monkeypatch.setattr(net, "forward", full)
    s.train_start(layer)
    s.train_run(5.0)
    info = s.trainer.info()
    assert info["status"] == "stopped" and "video memory" in info["message"]
    assert 64 <= info["fitsResolution"] < 128


def test_the_suggested_resolution_is_one_training_accepts(tmp_path, monkeypatch):
    from cppn_studio.document.serialize import TRAIN_RESOLUTION
    s, layer = _session(torch.device("cpu"), tmp_path, "a", resolution=256)
    lowest = T.step_floor(s.doc, s.doc.layers[0], TRAIN_RESOLUTION[0])
    assert T.fits_resolution(s.doc, s.doc.layers[0], lowest) == TRAIN_RESOLUTION[0]
    assert T.fits_resolution(s.doc, s.doc.layers[0], lowest - 1) is None


def test_a_run_that_fits_says_nothing_about_memory(tmp_path):
    s, layer = _session(torch.device("cpu"), tmp_path, "a")
    s.train_start(layer)
    s.train_run(60.0, until_step=2)
    assert s.trainer.info()["fitsResolution"] is None


def test_the_engine_keeps_to_the_cards_own_memory(monkeypatch):
    from torch.cuda._utils import _get_device_index
    asked = []

    def fraction(f, device=None):
        _get_device_index(device)  # as PyTorch does: a bare "cuda", with no index, is refused
        asked.append(f)

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (6 << 30, 8 << 30))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", fraction)
    D.limit_memory(torch.device("cuda"))  # what the app passes
    assert len(asked) == 1 and 0.8 <= asked[0] < 1.0  # room left for the screen and other programs
    assert D.memory_limit(torch.device("cuda")) is not None
    D.limit_memory(torch.device("cpu"))
    assert len(asked) == 1  # nothing to limit on the processor


@pytest.mark.parametrize("total_gb", [2, 4, 8, 24])
def test_the_limit_leaves_some_of_every_card_free(total_gb):
    f = D.memory_fraction(total_gb << 30)
    assert 0.5 <= f < 1.0 and (1 - f) * total_gb >= min(1.0, total_gb * 0.25) - 1e-9
