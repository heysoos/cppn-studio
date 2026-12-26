"""Training toward layers arranged in the program, and the ways of keeping a layer's original look."""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.net.coords import canvas_region
from cppn_studio.train import losses as L


def _png(colour=(220, 40, 40), size=(32, 32)):
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [32, 16], "z_dim": 4}})
    s.new_history()
    return s


def _add_target(s, colour=(220, 40, 40), scale=1.0):
    asset = s.import_asset(_png(colour), "t.png")["id"]
    layer_id = s.apply({"op": "add_image", "asset": asset})
    s.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"scale": scale}}})
    s.apply({"op": "set_layer", "id": layer_id, "props": {"target": True}})
    return layer_id


def _train(s, objectives, steps=40, **props):
    layer_id = s.doc.layers[0].id
    s.apply({"op": "set_train", "id": layer_id, "props": {"resolution": 64, "warmup": 0, "max_steps": steps, "objectives": objectives, **props}})
    s.train_start(layer_id)
    while s.train_run(0.5) is not None:
        pass
    return s.trainer


def _state(s):
    return {k: v.detach().cpu().clone() for k, v in s.ctx.nets.get(s.doc.layers[0]).state_dict().items()}


def test_target_layers_stay_out_of_the_picture_and_make_the_target(session):
    region = canvas_region(session.doc.canvas, 30, 20)
    before = composite_region(session.doc, region, session.ctx)
    _add_target(session)
    assert torch.equal(composite_region(session.doc, region, session.ctx), before)
    target = composite_region(session.doc, region, session.ctx, target=True)
    centre = target[10, 15]
    assert centre[3] == 1 and centre[0] > 0.8 and centre[1] < 0.2
    assert session.state()["undo"]["undoLabel"]


def test_training_toward_the_target_layers_brings_the_picture_to_them(session):
    _add_target(session)
    trainer = _train(session, [{"id": "t", "kind": "image", "source": "layers"}], steps=150, lr=3e-3)
    assert trainer.message == "Reached the step limit."
    assert all(torch.isfinite(torch.tensor(row[1])) for row in trainer.history) and len(trainer.history) >= 100


def test_areas_the_target_layers_leave_empty_do_not_count(session):
    _add_target(session, scale=0.4)  # a red square in the middle, nothing around it
    trainer = _train(session, [{"id": "t", "kind": "image", "source": "layers"}], steps=150, lr=3e-3)
    out = composite_region(session.doc, canvas_region(session.doc.canvas, 48, 32), session.ctx)
    red, green, blue = out[16, 24, :3].tolist()
    assert red > 0.7 and green < 0.3 and blue < 0.3
    assert all(torch.isfinite(torch.tensor(row[1])) for row in trainer.history)


def test_training_toward_target_layers_needs_one(session):
    trainer = _train(session, [{"id": "t", "kind": "image", "source": "layers"}], steps=5)
    assert trainer.status == "stopped" and "target" in trainer.message
    session.apply({"op": "set_layer", "id": session.doc.layers[0].id, "props": {"target": True}})
    with pytest.raises(CommandError, match="target"):
        session.train_start(session.doc.layers[0].id)


def test_detail_decides_how_fine_the_match_is(device):
    g = torch.Generator().manual_seed(0)
    smooth = torch.rand(6, 8, 3, generator=g).repeat_interleave(8, 0).repeat_interleave(8, 1).to(device)
    checker = ((torch.arange(48)[:, None] + torch.arange(64)[None, :]) % 2).float().to(device)[..., None] * 0.4 - 0.2
    textured = (smooth * 0.6 + 0.2) + checker  # the same blocks with a fine pattern on top
    assert float(L.image_loss(textured, smooth * 0.6 + 0.2, detail=1.0)) > 0.03
    assert float(L.image_loss(textured, smooth * 0.6 + 0.2, detail=0.125)) < 1e-3
    assert float(L.image_loss(1 - smooth, smooth, detail=0.125)) > 0.03  # the layout still counts


def test_the_original_is_kept_through_pause_resume_and_undo_until_updated(session, monkeypatch):
    monkeypatch.setattr(L, "load_vgg", lambda device: L.VGGFeatures().eval().to(device))  # random weights: no download
    _add_target(session)
    layer = session.doc.layers[0]
    start = _state(session)
    assert session.ctx.nets.anchor(layer) is None and session.state()["anchors"] == {}
    objectives = [{"id": "t", "kind": "image", "source": "layers"}, {"id": "keep", "kind": "style", "source": "original", "weight": 0.5}]
    session.apply({"op": "set_train", "id": layer.id, "props": {"resolution": 64, "warmup": 0, "objectives": objectives}})
    session.train_start(layer.id)
    session.train_run(0.3)
    session.train_pause()
    session.train_resume()
    session.train_run(0.3)
    session.train_stop()
    layer = session.doc.layers[0]
    kept = session.ctx.nets.anchor(layer)
    assert all(torch.equal(kept[k], start[k]) for k in start) and list(session.state()["anchors"]) == [layer.id]
    assert not torch.equal(_state(session)["readout.weight"], start["readout.weight"])
    assert session.trainer.history[0][2]["keep"] < 1e-6 < session.trainer.history[-1][2]["keep"]  # zero at the original, then it pulls back

    session.train_start(layer.id)  # a new run still compares against the first original
    session.train_stop()
    session.undo()
    assert torch.equal(session.ctx.nets.anchor(session.doc.layers[0])["readout.weight"], start["readout.weight"])

    session.redo()
    session.train_anchor(layer.id)  # "Update": the picture as it is now becomes the original
    assert torch.equal(session.ctx.nets.anchor(session.doc.layers[0])["readout.weight"], _state(session)["readout.weight"])

    session.apply({"op": "reseed", "id": layer.id, "seed": 99})  # a new network has no original yet
    assert session.ctx.nets.anchor(session.doc.layers[0]) is None


def test_the_leash_holds_the_weights_near_the_original(device, tmp_path):
    image = {"id": "t", "kind": "image", "source": "layers"}

    def drift(name, objectives):
        s = Session(device, tmp_path / name / "work", tmp_path / name / "home", seed=4)
        s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
        s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [32, 16], "z_dim": 4}})
        _add_target(s)
        start = _state(s)
        trainer = _train(s, objectives, steps=60, lr=3e-3)
        now = _state(s)
        return sum(float(((now[k] - start[k]) ** 2).sum()) for k in start), trainer

    free, _ = drift("free", [image])
    held, trainer = drift("held", [image, {"id": "leash", "kind": "anchor", "weight": 50.0}])
    assert held < 0.5 * free
    assert trainer.history[0][2]["leash"] == 0 and trainer.history[-1][2]["leash"] > 0


def test_the_original_is_saved_with_the_project(session, tmp_path):
    _add_target(session)
    layer = session.doc.layers[0]
    start = _state(session)
    _train(session, [{"id": "t", "kind": "image", "source": "layers"}], steps=10)
    session.save(tmp_path / "p.cppn")
    session.new(300, 200, 300.0)
    session.open(tmp_path / "p.cppn")
    kept = session.ctx.nets.anchor(session.doc.layers[0])
    assert kept is not None and all(torch.equal(kept[k], start[k]) for k in start)
    assert session.doc.layers[1].target is True and session.doc.layers[0].id == layer.id


def test_objective_sources_are_checked(session):
    layer_id = session.doc.layers[0].id
    for bad in ({"kind": "image", "source": "layer"}, {"kind": "image", "source": "nowhere"}, {"kind": "image", "source": "layers", "detail": 0}):
        with pytest.raises(CommandError):
            session.apply({"op": "set_train", "id": layer_id, "props": {"objectives": [{"id": "a", **bad}]}})
    ok = [{"id": "a", "kind": "style", "source": "original"}, {"id": "b", "kind": "spectral", "source": "original"}, {"id": "c", "kind": "anchor"}, {"id": "d", "kind": "image", "source": "original"}]
    session.apply({"op": "set_train", "id": layer_id, "props": {"objectives": ok}})


@pytest.mark.skipif(not L.vgg_weights_present(), reason="the VGG19 weights are not in torch's cache")
def test_the_real_style_model_loads_and_sees_texture():
    vgg = L.load_vgg("cpu")
    g = torch.Generator().manual_seed(0)
    noise, flat = torch.rand(64, 64, 3, generator=g), torch.full((64, 64, 3), 0.5)
    taps = vgg(noise)
    assert [t.shape[1] for t in taps] == [64, 128, 256, 512, 512]
    grams = [L.gram(t) for t in taps]
    assert float(L.style_loss(vgg(noise), grams, [1, 1, 1, 1, 1])) < 1e-9 < float(L.style_loss(vgg(flat), grams, [1, 1, 1, 1, 1]))


def test_images_added_together_are_one_undo_step(session):
    for colour in ((200, 0, 0), (0, 200, 0), (0, 0, 200)):
        session.apply({"op": "add_image", "asset": session.import_asset(_png(colour), "a.png")["id"]}, gesture="batch")
    assert len(session.doc.layers) == 4
    session.undo()
    assert len(session.doc.layers) == 1


def test_the_original_can_be_looked_at(session):
    from fastapi.testclient import TestClient

    from cppn_studio.app.server import create_app

    layer = session.doc.layers[0]
    _add_target(session)
    with TestClient(create_app(session, None), base_url="http://127.0.0.1", headers={"host": "127.0.0.1"}) as client:
        assert client.get(f"/api/layers/{layer.id}/original").status_code == 404  # nothing kept yet
        before = session.original_image(layer.id)
        assert before is None
        _train(session, [{"id": "t", "kind": "image", "source": "layers"}], steps=40, lr=3e-3)
        first = session.state()["anchors"][layer.id]
        reply = client.get(f"/api/layers/{layer.id}/original?size=48")
        assert reply.status_code == 200 and reply.headers["content-type"] == "image/png"
        picture = np.asarray(Image.open(io.BytesIO(reply.content)).convert("RGB"))
        assert picture.shape == (32, 48, 3)
        original = session.original_image(layer.id, 48)
        now = (composite_region(type(session.doc)(session.doc.canvas, [session.doc.layers[0]]), canvas_region(session.doc.canvas, 48, 32), session.ctx)[..., :3] * 255).round().cpu().numpy()
        assert np.abs(original.astype(float) - now).mean() > 3  # the original is the picture from before training
        session.train_anchor(layer.id)
        assert session.state()["anchors"][layer.id] != first  # a new original: the thumbnail must be fetched again
        assert np.abs(session.original_image(layer.id, 48).astype(float) - now).mean() < 1.5


def test_a_layer_clipped_onto_a_target_changes_what_is_trained_toward_when_it_changes(session):
    """A layer clipped to a target is part of the target's picture without being marked itself."""
    _add_target(session, colour=(255, 255, 255))
    top = session.apply({"op": "add_image", "asset": session.import_asset(_png((40, 40, 220)), "top.png")["id"]})
    session.apply({"op": "set_layer", "id": top, "props": {"clip": True}})
    layer_id = session.doc.layers[0].id
    # a learning rate of next to nothing: only the target can change the loss from one step to the next
    session.apply({"op": "set_train", "id": layer_id, "props": {"resolution": 64, "warmup": 0, "lr": 1e-9, "objectives": [{"id": "t", "kind": "image", "source": "layers"}]}})
    session.train_start(layer_id)

    def loss(inverted):
        session.apply({"op": "set_layer", "id": top, "props": {"adjust": {"invert": inverted}}})
        session.train_run(60.0, until_step=session.trainer.step + 1)
        return session.trainer.last["objectives"]["t"]

    blue, yellow, blue_again = loss(False), loss(True), loss(False)
    session.train_stop()
    assert yellow != pytest.approx(blue, rel=0.05)
    assert blue_again == pytest.approx(blue, rel=1e-3)


def test_the_original_picture_shows_the_layers_colour_settings(session):
    """It is a picture of this layer, so it looks as the layer would on the canvas."""
    layer = session.doc.layers[0]
    _add_target(session)
    _train(session, [{"id": "t", "kind": "image", "source": "layers"}], steps=5)
    plain = session.original_image(layer.id, 48).astype(int)
    session.apply({"op": "set_layer", "id": layer.id, "props": {"adjust": {"invert": True}}})
    assert np.abs(session.original_image(layer.id, 48).astype(int) - (255 - plain)).max() <= 1
