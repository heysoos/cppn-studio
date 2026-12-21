import io
import zipfile

import numpy as np
import pytest
import safetensors.torch
import torch
from PIL import Image

from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.model import ImageInputSpec, Mask, Transform
from cppn_studio.document.serialize import DocumentError, ProjectVersionError, doc_to_json
from cppn_studio.factory import new_image_layer, random_document
from cppn_studio.net.coords import canvas_region
from cppn_studio.project.file import ProjectError, load_project, save_project
from cppn_studio.render.layer import RenderContext


def _asset(ctx, tmp_path, name, colour):
    path = tmp_path / name
    Image.new("RGB", (8, 8), colour).save(path)
    return ctx.assets.add_file(path)


def test_save_load_render_is_identical(ctx, tmp_path, device):
    doc = random_document(120, 80, 2, seed=5, preset="tiny")
    region = canvas_region(doc.canvas)
    with torch.no_grad():  # make the weights differ from what the seed alone would give
        ctx.nets.get(doc.layers[0]).readout.weight.add_(0.5)
    before = composite_region(doc, region, ctx)

    save_project(tmp_path / "p.cppn", doc, ctx.nets, ctx.assets)
    doc2, nets2, assets2 = load_project(tmp_path / "p.cppn", device, tmp_path / "work")
    after = composite_region(doc2, region, RenderContext(device, assets2, nets2))

    assert doc2 == doc
    assert (after - before).abs().max() <= 1e-6


def test_assets_masks_and_image_inputs_survive_a_round_trip(ctx, tmp_path, device):
    doc = random_document(60, 40, 1, seed=2, preset="tiny")
    doc.layers.append(new_image_layer("photo", _asset(ctx, tmp_path, "photo.png", (200, 30, 30))))
    doc.layers[0].mask = Mask(asset=_asset(ctx, tmp_path, "mask.png", (128, 128, 128)), transform=Transform())
    doc.layers[0].net.image_inputs = [ImageInputSpec(asset=_asset(ctx, tmp_path, "in.png", (10, 90, 10)))]
    doc.layers[1].opacity = 0.5
    region = canvas_region(doc.canvas)
    before = composite_region(doc, region, ctx)

    save_project(tmp_path / "p.cppn", doc, ctx.nets, ctx.assets)
    doc2, nets2, assets2 = load_project(tmp_path / "p.cppn", device, tmp_path / "work")
    after = composite_region(doc2, region, RenderContext(device, assets2, nets2))
    assert (after - before).abs().max() <= 1e-6


def test_zip_layout_and_only_referenced_assets(ctx, tmp_path):
    doc = random_document(60, 40, 2, seed=2, preset="tiny")
    used = _asset(ctx, tmp_path, "used.png", (1, 2, 3))
    _asset(ctx, tmp_path, "unused.png", (9, 9, 9))
    doc.layers.append(new_image_layer("photo", used))
    save_project(tmp_path / "p.cppn", doc, ctx.nets, ctx.assets)
    with zipfile.ZipFile(tmp_path / "p.cppn") as z:
        names = set(z.namelist())
    assert names == {
        "document.json",
        f"weights/{doc.layers[0].id}.safetensors",
        f"weights/{doc.layers[1].id}.safetensors",
        f"assets/{used}.png",
    }


def test_failed_save_leaves_the_old_file_intact(ctx, tmp_path, monkeypatch):
    doc = random_document(60, 40, 1, seed=2, preset="tiny")
    target = tmp_path / "p.cppn"
    save_project(target, doc, ctx.nets, ctx.assets)
    original = target.read_bytes()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(safetensors.torch, "save", boom)
    doc.layers[0].name = "renamed"
    with pytest.raises(OSError):
        save_project(target, doc, ctx.nets, ctx.assets)
    assert target.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir()] == ["p.cppn"]


def test_invalid_document_is_not_saved(ctx, tmp_path):
    doc = random_document(60, 40, 1, seed=2, preset="tiny")
    doc.layers[0].opacity = 2.0
    with pytest.raises(DocumentError):
        save_project(tmp_path / "p.cppn", doc, ctx.nets, ctx.assets)
    assert not list(tmp_path.iterdir())


def test_saving_with_a_missing_asset_is_refused(ctx, tmp_path):
    doc = random_document(60, 40, 1, seed=2, preset="tiny")
    doc.layers.append(new_image_layer("photo", "0123456789abcdef"))
    with pytest.raises(ProjectError, match="0123456789abcdef"):
        save_project(tmp_path / "p.cppn", doc, ctx.nets, ctx.assets)
    assert not list(tmp_path.iterdir())


def _rewrite(src, dst, replace=None, drop=()):
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for name in zin.namelist():
            if name in drop or any(name.startswith(d) for d in drop):
                continue
            data = zin.read(name)
            if replace and name in replace:
                data = replace[name](data)
            zout.writestr(name, data)


def test_newer_schema_is_rejected(ctx, tmp_path, device):
    doc = random_document(60, 40, 1, seed=2, preset="tiny")
    save_project(tmp_path / "p.cppn", doc, ctx.nets, ctx.assets)
    _rewrite(tmp_path / "p.cppn", tmp_path / "new.cppn", replace={"document.json": lambda b: b.replace(b'"schema": 9', b'"schema": 99')})
    with pytest.raises(ProjectVersionError):
        load_project(tmp_path / "new.cppn", device, tmp_path / "work")


def test_missing_asset_is_reported(ctx, tmp_path, device):
    doc = random_document(60, 40, 1, seed=2, preset="tiny")
    used = _asset(ctx, tmp_path, "used.png", (1, 2, 3))
    doc.layers.append(new_image_layer("photo", used))
    save_project(tmp_path / "p.cppn", doc, ctx.nets, ctx.assets)
    _rewrite(tmp_path / "p.cppn", tmp_path / "broken.cppn", drop=("assets/",))
    with pytest.raises(ProjectError, match=used):
        load_project(tmp_path / "broken.cppn", device, tmp_path / "work")


def test_missing_weights_are_rebuilt_from_the_seed(ctx, tmp_path, device):
    doc = random_document(60, 40, 1, seed=2, preset="tiny")
    region = canvas_region(doc.canvas)
    before = composite_region(doc, region, ctx)
    save_project(tmp_path / "p.cppn", doc, ctx.nets, ctx.assets)
    _rewrite(tmp_path / "p.cppn", tmp_path / "noweights.cppn", drop=("weights/",))
    doc2, nets2, assets2 = load_project(tmp_path / "noweights.cppn", device, tmp_path / "work")
    after = composite_region(doc2, region, RenderContext(device, assets2, nets2))
    assert (after - before).abs().max() <= 1e-6


def test_not_a_zip_is_reported(tmp_path, device):
    (tmp_path / "junk.cppn").write_bytes(b"this is not a project")
    with pytest.raises(ProjectError):
        load_project(tmp_path / "junk.cppn", device, tmp_path / "work")


def test_missing_file_is_reported(tmp_path, device):
    with pytest.raises(ProjectError, match="nope.cppn"):
        load_project(tmp_path / "nope.cppn", device, tmp_path / "work")


def test_thumb_is_written_when_given(ctx, tmp_path):
    doc = random_document(60, 40, 1, seed=2, preset="tiny")
    thumb = np.zeros((20, 30, 3), np.uint8)
    thumb[..., 0] = 255
    save_project(tmp_path / "p.cppn", doc, ctx.nets, ctx.assets, thumb=thumb)
    with zipfile.ZipFile(tmp_path / "p.cppn") as z:
        img = Image.open(io.BytesIO(z.read("thumb.png")))
        assert img.size == (30, 20) and img.getpixel((0, 0))[:3] == (255, 0, 0)


def test_document_json_inside_the_zip_is_the_serialised_document(ctx, tmp_path):
    doc = random_document(60, 40, 1, seed=2, preset="tiny")
    save_project(tmp_path / "p.cppn", doc, ctx.nets, ctx.assets)
    with zipfile.ZipFile(tmp_path / "p.cppn") as z:
        assert z.read("document.json").decode("utf-8") == doc_to_json(doc, indent=2)
