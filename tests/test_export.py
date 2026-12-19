import json

import numpy as np
import pytest
import tifffile
import torch
import torch.nn.functional as F
from PIL import Image

import cppn_studio.export.export as export_module
from cppn_studio.composite.compositor import composite_region, flatten
from cppn_studio.document.model import Canvas, Document
from cppn_studio.export.export import export_document, export_layers
from cppn_studio.export.options import (
    PNG_LIMIT_BYTES,
    TIFF_LIMIT_BYTES,
    ExportCancelled,
    ExportOptions,
    ExportTooLargeError,
    check,
    estimate_bytes,
    size_from_print,
)
from cppn_studio.export.writer import srgb_icc
from cppn_studio.factory import new_image_layer, random_document
from cppn_studio.net.coords import canvas_region


def DOC():
    return random_document(300, 200, 2, seed=2, preset="tiny")


def test_tiff16_matches_the_composite(ctx, tmp_path):
    doc, out = DOC(), tmp_path / "a.tif"
    export_document(doc, ctx, out, ExportOptions(300, 200, tile=64))
    arr = tifffile.imread(out)
    ref = flatten(composite_region(doc, canvas_region(doc.canvas), ctx), None)
    assert arr.shape == (200, 300, 3) and arr.dtype == np.uint16
    assert np.abs(arr.astype(np.int64) - np.rint(ref.cpu().numpy() * 65535)).max() <= 7  # 1e-4 in 16-bit steps
    assert [p.name for p in tmp_path.iterdir()] == ["a.tif"]


def test_tiff_carries_dpi_and_srgb_profile(ctx, tmp_path):
    out = tmp_path / "a.tif"
    export_document(DOC(), ctx, out, ExportOptions(300, 200, dpi=300.0, tile=64))
    with tifffile.TiffFile(out) as tif:
        page = tif.pages[0]
        num, den = page.tags["XResolution"].value
        assert num / den == pytest.approx(300.0)
        assert int(page.tags["ResolutionUnit"].value) == 2  # inch
        assert page.tags[34675].value == srgb_icc()
        assert not tif.is_bigtiff and page.is_tiled and page.tilewidth == 64


def test_no_seams_or_dark_edges_when_size_is_not_a_tile_multiple(ctx, tmp_path):
    Image.new("RGB", (301, 203), (200, 200, 200)).save(tmp_path / "flat.png")
    doc = Document(Canvas(301, 203), [new_image_layer("flat", ctx.assets.add_file(tmp_path / "flat.png"))])
    out = tmp_path / "a.tif"
    export_document(doc, ctx, out, ExportOptions(301, 203, tile=64, supersample=2))
    arr = tifffile.imread(out).astype(np.float64) / 65535
    assert arr.shape == (203, 301, 3)
    assert np.abs(arr - arr[101, 150]).max() <= 0.01
    assert arr[101, 150, 0] == pytest.approx(200 / 255, abs=0.01)


def test_supersampling_equals_averaging_a_larger_render(ctx, tmp_path):
    doc, out = DOC(), tmp_path / "a.tif"
    export_document(doc, ctx, out, ExportOptions(300, 200, tile=64, supersample=2))
    big = flatten(composite_region(doc, canvas_region(doc.canvas, 600, 400), ctx), None)
    ref = F.avg_pool2d(big.permute(2, 0, 1).unsqueeze(0), 2)[0].permute(1, 2, 0)
    arr = tifffile.imread(out)
    assert np.abs(arr.astype(np.int64) - np.rint(ref.cpu().numpy() * 65535)).max() <= 7
    with tifffile.TiffFile(out) as tif:
        assert tif.pages[0].tilewidth == 32  # written tile shrinks so a rendered tile stays within opts.tile


def test_png8(ctx, tmp_path):
    doc, out = DOC(), tmp_path / "a.png"
    export_document(doc, ctx, out, ExportOptions(300, 200, format="png8", tile=64))
    with Image.open(out) as img:
        assert img.size == (300, 200) and img.mode == "RGB"
        assert img.info["dpi"][0] == pytest.approx(300, abs=0.1)
        assert img.info.get("icc_profile")
        arr = np.asarray(img)
    ref = flatten(composite_region(doc, canvas_region(doc.canvas), ctx), None)
    assert np.abs(arr.astype(np.int64) - np.rint(ref.cpu().numpy() * 255)).max() <= 1


def test_alpha_export_has_four_channels(ctx, tmp_path):
    export_document(DOC(), ctx, tmp_path / "a.tif", ExportOptions(300, 200, tile=64, alpha=True))
    arr = tifffile.imread(tmp_path / "a.tif")
    assert arr.shape == (200, 300, 4) and arr[..., 3].min() == 65535
    export_document(Document(Canvas(300, 200), []), ctx, tmp_path / "empty.tif", ExportOptions(300, 200, tile=64, alpha=True))
    assert tifffile.imread(tmp_path / "empty.tif").max() == 0


def test_flattened_export_uses_the_canvas_background(ctx, tmp_path):
    doc = Document(Canvas(64, 64, background="#ff0000"), [])
    export_document(doc, ctx, tmp_path / "bg.tif", ExportOptions(64, 64, tile=64))
    assert tifffile.imread(tmp_path / "bg.tif")[10, 10].tolist() == [65535, 0, 0]
    export_document(Document(Canvas(64, 64), []), ctx, tmp_path / "white.tif", ExportOptions(64, 64, tile=64))
    assert tifffile.imread(tmp_path / "white.tif")[10, 10].tolist() == [65535, 65535, 65535]


def test_bigtiff_flag(ctx, tmp_path):
    export_document(DOC(), ctx, tmp_path / "big.tif", ExportOptions(300, 200, format="bigtiff16", tile=64))
    with tifffile.TiffFile(tmp_path / "big.tif") as tif:
        assert tif.is_bigtiff and tif.pages[0].asarray().shape == (200, 300, 3)


def test_export_at_another_size_keeps_the_picture(ctx, tmp_path):
    doc = DOC()
    export_document(doc, ctx, tmp_path / "small.tif", ExportOptions(150, 100, tile=64))
    ref = flatten(composite_region(doc, canvas_region(doc.canvas, 150, 100), ctx), None)
    arr = tifffile.imread(tmp_path / "small.tif")
    assert arr.shape == (100, 150, 3)
    assert np.abs(arr.astype(np.int64) - np.rint(ref.cpu().numpy() * 65535)).max() <= 7


def test_size_from_print():
    assert size_from_print(24, 36, 300) == (7200, 10800)
    assert size_from_print(8.5, 11, 150) == (1275, 1650)


def test_estimate_bytes():
    assert estimate_bytes(ExportOptions(300, 200)) == 300 * 200 * 3 * 2
    assert estimate_bytes(ExportOptions(300, 200, alpha=True)) == 300 * 200 * 4 * 2
    assert estimate_bytes(ExportOptions(300, 200, format="png8")) == 300 * 200 * 3
    assert TIFF_LIMIT_BYTES == 4 * 1024**3 and PNG_LIMIT_BYTES == 2 * 1024**3


@pytest.mark.parametrize(
    "opts",
    [
        ExportOptions(300, 200, format="jpeg"),
        ExportOptions(300, 200, supersample=3),
        ExportOptions(300, 200, tile=100),
        ExportOptions(300, 200, tile=0),
        ExportOptions(0, 0),
        ExportOptions(300, 300),
    ],
)
def test_check_rejects_bad_options(opts):
    with pytest.raises(ValueError):
        check(opts, Canvas(300, 200))


def test_check_allows_tiny_aspect_rounding():
    check(ExportOptions(7200, 10801), Canvas(7200, 10800))


def test_oversize_tiff_is_refused_before_rendering(ctx, tmp_path):
    with pytest.raises(ExportTooLargeError, match="bigtiff16"):
        export_document(random_document(40000, 40000, 1, 1, preset="tiny"), ctx, tmp_path / "x.tif", ExportOptions(40000, 40000))
    assert not list(tmp_path.iterdir())
    check(ExportOptions(40000, 40000, format="bigtiff16"), Canvas(40000, 40000))
    with pytest.raises(ExportTooLargeError):
        check(ExportOptions(40000, 40000, format="png8"), Canvas(40000, 40000))


def test_aspect_mismatch_is_refused(ctx, tmp_path):
    with pytest.raises(ValueError, match="aspect"):
        export_document(DOC(), ctx, tmp_path / "x.tif", ExportOptions(300, 300, tile=64))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fmt, name", [("tiff16", "a.tif"), ("png8", "a.png")])
def test_cancel_removes_the_partial_file(ctx, tmp_path, fmt, name):
    calls = iter([False, True])
    with pytest.raises(ExportCancelled):
        export_document(DOC(), ctx, tmp_path / name, ExportOptions(300, 200, format=fmt, tile=64), should_cancel=lambda: next(calls, True))
    assert not list(tmp_path.iterdir())


def test_failure_mid_export_removes_the_partial_file_and_keeps_an_old_export(ctx, tmp_path, monkeypatch):
    out = tmp_path / "a.tif"
    export_document(DOC(), ctx, out, ExportOptions(300, 200, tile=64))
    original = out.read_bytes()
    real, count = export_module.composite_region, {"n": 0}

    def flaky(*args, **kwargs):
        count["n"] += 1
        if count["n"] == 3:
            raise RuntimeError("boom")
        return real(*args, **kwargs)

    monkeypatch.setattr(export_module, "composite_region", flaky)
    with pytest.raises(RuntimeError, match="boom"):
        export_document(DOC(), ctx, out, ExportOptions(300, 200, tile=64))
    assert out.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir()] == ["a.tif"]


def test_progress_reports_every_tile(ctx, tmp_path):
    seen = []
    export_document(DOC(), ctx, tmp_path / "a.tif", ExportOptions(300, 200, tile=64), progress=lambda done, total: seen.append((done, total)))
    assert len(seen) == 20 and seen[0] == (1, 20) and seen[-1] == (20, 20)


def test_export_creates_missing_folders(ctx, tmp_path):
    out = tmp_path / "deep" / "er" / "a.tif"
    export_document(DOC(), ctx, out, ExportOptions(300, 200, tile=64))
    assert out.is_file()


def test_export_layers(ctx, tmp_path):
    doc = DOC()
    doc.layers[1].name = "Glow Top"
    doc.layers[1].opacity = 0.6
    doc.layers[1].blend = "screen"
    files = export_layers(doc, ctx, tmp_path, ExportOptions(300, 200, tile=64))
    assert [f.name for f in files] == ["00_layer-0_normal_100.tif", "01_glow-top_screen_060.tif"]
    top = tifffile.imread(files[1])
    assert top.shape == (200, 300, 4) and top[..., 3].min() == 65535  # opacity is not baked in
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest[1] == {"file": "01_glow-top_screen_060.tif", "name": "Glow Top", "blend": "screen", "opacity": 0.6, "order": 1}
    assert len(manifest) == 2 and manifest[0]["order"] == 0


def test_export_layers_as_png_and_skips_hidden_layers(ctx, tmp_path):
    doc = DOC()
    doc.layers[0].visible = False
    files = export_layers(doc, ctx, tmp_path, ExportOptions(300, 200, format="png8", tile=64))
    assert [f.name for f in files] == ["01_layer-1_screen_060.png"]
    with Image.open(files[0]) as img:
        assert img.mode == "RGBA" and img.size == (300, 200)
    assert [m["file"] for m in json.loads((tmp_path / "manifest.json").read_text())] == ["01_layer-1_screen_060.png"]


def test_export_layers_bakes_the_mask_into_alpha(ctx, tmp_path):
    from cppn_studio.document.model import Mask, Transform

    half = np.zeros((40, 60), np.uint8)
    half[:, 30:] = 255
    Image.fromarray(half).save(tmp_path / "half.png")
    doc = random_document(300, 200, 1, seed=2, preset="tiny")
    doc.layers[0].mask = Mask(asset=ctx.assets.add_file(tmp_path / "half.png"), transform=Transform())
    out = tmp_path / "layers"
    files = export_layers(doc, ctx, out, ExportOptions(300, 200, tile=64))
    alpha = tifffile.imread(files[0])[..., 3]
    assert alpha[100, 40] == 0 and alpha[100, 260] == 65535


def test_cancelled_layer_export_leaves_no_files(ctx, tmp_path):
    calls = iter([False] * 25)  # cancels part-way through the second layer
    with pytest.raises(ExportCancelled):
        export_layers(DOC(), ctx, tmp_path / "layers", ExportOptions(300, 200, tile=64), should_cancel=lambda: next(calls, True))
    assert not list((tmp_path / "layers").iterdir())


# --- layer effects ---


def _blurred_doc(ctx, tmp_path):
    from cppn_studio.document.model import Effect

    px = np.zeros((4, 4, 4), np.uint8)
    px[:, :2] = (255, 0, 0, 255)
    path = tmp_path / "half.png"
    Image.fromarray(px).save(path)
    layer = new_image_layer("half", ctx.assets.add_file(path))
    layer.effects = [Effect(id="b", kind="blur", params={"radius": 0.05})]
    return Document(Canvas(100, 100), [layer])


def test_tiles_match_whole(ctx, tmp_path):
    doc = _blurred_doc(ctx, tmp_path)
    export_document(doc, ctx, tmp_path / "whole.png", ExportOptions(100, 100, format="png8", tile=128, alpha=True))
    export_document(doc, ctx, tmp_path / "tiled.png", ExportOptions(100, 100, format="png8", tile=64, alpha=True))
    a = np.asarray(Image.open(tmp_path / "whole.png")).astype(int)
    b = np.asarray(Image.open(tmp_path / "tiled.png")).astype(int)
    assert np.abs(a - b).max() <= 1


def test_unbounded_reach_rendered_once(ctx, tmp_path, monkeypatch):
    from types import SimpleNamespace

    import cppn_studio.composite.compositor as compositor_module
    from cppn_studio.document.model import Effect
    from cppn_studio.effects import registry
    from cppn_studio.effects.base import EffectSpec

    spec = EffectSpec(kind="mirror", label="m", group="Distort", help="", params=(), training="exact", local=False, picture="split")
    stubs = {**registry.effects(), "mirror": SimpleNamespace(SPEC=spec, REACH="inf", apply=lambda rgba, p, soft=False: rgba.flip(1))}
    monkeypatch.setattr(registry, "effects", lambda: stubs)
    doc = _blurred_doc(ctx, tmp_path)
    doc.layers[0].effects = [Effect(id="m", kind="mirror")]
    calls = []
    real = compositor_module.render_layer
    monkeypatch.setattr(compositor_module, "render_layer", lambda *a, **k: calls.append(1) or real(*a, **k))
    opts = lambda tile: ExportOptions(100, 100, format="png8", tile=tile, alpha=True)  # noqa: E731
    export_document(doc, ctx, tmp_path / "tiled.png", opts(64))
    assert len(calls) == 1
    export_document(doc, ctx, tmp_path / "whole.png", opts(128))
    a = np.asarray(Image.open(tmp_path / "whole.png")).astype(int)
    b = np.asarray(Image.open(tmp_path / "tiled.png")).astype(int)
    assert np.abs(a - b).max() <= 1
    assert a[50, 99, 3] == 255 and a[50, 0, 3] == 0  # flipped: opaque side now on the right


def test_unbounded_reach_with_non_square_pixels(ctx, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from cppn_studio.document.model import Effect
    from cppn_studio.effects import registry
    from cppn_studio.effects.base import EffectSpec

    spec = EffectSpec(kind="mirror2", label="m", group="Distort", help="", params=(), training="exact", local=False, picture="split")
    stubs = {**registry.effects(), "mirror2": SimpleNamespace(SPEC=spec, REACH="inf", apply=lambda rgba, p, soft=False: rgba.flip(0, 1))}
    monkeypatch.setattr(registry, "effects", lambda: stubs)
    doc = _blurred_doc(ctx, tmp_path)
    doc.canvas = Canvas(300, 200)
    doc.layers[0].effects = [Effect(id="m", kind="mirror2")]
    opts = lambda tile: ExportOptions(301, 200, format="png8", tile=tile, alpha=True)  # noqa: E731
    export_document(doc, ctx, tmp_path / "tiled.png", opts(16))
    export_document(doc, ctx, tmp_path / "whole.png", opts(512))
    a = np.asarray(Image.open(tmp_path / "whole.png")).astype(int)
    b = np.asarray(Image.open(tmp_path / "tiled.png")).astype(int)
    assert np.abs(a - b).max() <= 1


def test_large_finite_reach_renders_the_canvas_once(ctx, tmp_path, monkeypatch):
    """A default Twirl reaches a whole short side, so each tile's padding takes in most of the canvas: one shared render."""
    import cppn_studio.composite.compositor as compositor_module
    from cppn_studio.document.model import Effect

    doc = _blurred_doc(ctx, tmp_path)
    doc.canvas = Canvas(300, 200)
    doc.layers[0].effects = [Effect(id="t", kind="twirl")]
    pixels = []
    real = compositor_module.render_layer
    monkeypatch.setattr(compositor_module, "render_layer", lambda layer, canvas, region, *a, **k: pixels.append(region.width * region.height) or real(layer, canvas, region, *a, **k))
    opts = lambda tile: ExportOptions(300, 200, format="png8", tile=tile, alpha=True)  # noqa: E731
    export_document(doc, ctx, tmp_path / "tiled.png", opts(64))
    assert pixels == [300 * 200]
    export_document(doc, ctx, tmp_path / "whole.png", opts(512))
    a = np.asarray(Image.open(tmp_path / "whole.png")).astype(int)
    b = np.asarray(Image.open(tmp_path / "tiled.png")).astype(int)
    assert np.array_equal(a, b)


def test_small_reach_tiles_stay_tile_sized(ctx, tmp_path, monkeypatch):
    import cppn_studio.composite.compositor as compositor_module

    doc = _blurred_doc(ctx, tmp_path)  # blur 0.05: padding of a few pixels, never the whole canvas
    doc.canvas = Canvas(400, 400)
    sizes = []
    real = compositor_module.render_layer
    monkeypatch.setattr(compositor_module, "render_layer", lambda layer, canvas, region, *a, **k: sizes.append(region.width * region.height) or real(layer, canvas, region, *a, **k))
    export_document(doc, ctx, tmp_path / "tiled.png", ExportOptions(400, 400, format="png8", tile=64, alpha=True))
    assert len(sizes) == 49 and max(sizes) < 400 * 400


def test_whole_canvas_effects_fall_back_to_the_cpu_when_out_of_memory(ctx, tmp_path, monkeypatch):
    import cppn_studio.composite.compositor as compositor_module
    from cppn_studio.document.model import Effect

    doc = _blurred_doc(ctx, tmp_path)
    doc.layers[0].effects = [Effect(id="t", kind="twirl")]
    opts = ExportOptions(100, 100, format="png8", tile=64, alpha=True)
    export_document(doc, ctx, tmp_path / "plain.png", opts)
    real, seen = compositor_module.effected, []

    def flaky(rgba, *a, **k):
        seen.append(rgba.device.type)
        if len(seen) == 1:
            raise torch.OutOfMemoryError("no room")
        return real(rgba, *a, **k)

    monkeypatch.setattr(compositor_module, "effected", flaky)
    export_document(doc, ctx, tmp_path / "retried.png", opts)
    assert seen == [ctx.device.type, "cpu"]
    a = np.asarray(Image.open(tmp_path / "plain.png")).astype(int)
    b = np.asarray(Image.open(tmp_path / "retried.png")).astype(int)
    assert np.abs(a - b).max() <= 1
