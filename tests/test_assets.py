import numpy as np
import pytest
import tifffile
import torch
from PIL import Image

from cppn_studio.assets.sample import image_extent, sample_image
from cppn_studio.assets.store import AssetStore, decode_image


def _mid_grey_image(mode, size):
    if mode == "P":
        # an adaptive palette holds the exact grey; the default web palette would snap it to 153
        return Image.new("RGB", size, (128, 128, 128)).convert("P", palette=Image.Palette.ADAPTIVE)
    fill = {"L": 128, "LA": (128, 255), "RGB": (128, 128, 128), "RGBA": (128, 128, 128, 255), "CMYK": (0, 0, 0, 127)}[mode]
    return Image.new(mode, size, fill)


def _half_red_half_blue(path, size=64):
    arr = np.zeros((size, size, 3), np.uint8)
    arr[:, : size // 2, 0] = 255
    arr[:, size // 2 :, 2] = 255
    Image.fromarray(arr).save(path)
    return path


@pytest.mark.parametrize("mode", ["L", "LA", "P", "RGB", "RGBA", "CMYK"])
def test_decode_normalises_every_mode_to_rgba(tmp_path, mode):
    p = tmp_path / ("img.jpg" if mode == "CMYK" else "img.png")
    _mid_grey_image(mode, (6, 4)).save(p)
    arr, had_alpha = decode_image(p)
    assert arr.shape == (4, 6, 4) and arr.dtype == np.uint8
    assert had_alpha == (mode in ("LA", "RGBA"))
    assert all(abs(int(arr[0, 0, c]) - 128) <= 3 for c in range(3))
    assert arr[0, 0, 3] == 255


def test_decode_keeps_real_alpha(tmp_path):
    Image.new("RGBA", (6, 4), (10, 20, 30, 77)).save(tmp_path / "a.png")
    arr, had_alpha = decode_image(tmp_path / "a.png")
    assert had_alpha and arr[2, 3].tolist() == [10, 20, 30, 77]


def test_decode_keeps_16_bit_tiff(tmp_path):
    tifffile.imwrite(tmp_path / "g.tif", np.full((4, 6), 40000, np.uint16))
    arr, had_alpha = decode_image(tmp_path / "g.tif")
    assert arr.shape == (4, 6, 4) and arr.dtype == np.uint16 and not had_alpha
    assert arr[0, 0, 0] == 40000 and arr[0, 0, 2] == 40000 and arr[0, 0, 3] == 65535


def test_decode_16_bit_rgba_tiff(tmp_path):
    data = np.zeros((4, 6, 4), np.uint16)
    data[..., 0] = 60000
    data[..., 3] = 30000
    tifffile.imwrite(tmp_path / "c.tif", data, photometric="rgb", extrasamples=["unassalpha"])
    arr, had_alpha = decode_image(tmp_path / "c.tif")
    assert had_alpha and arr[1, 1].tolist() == [60000, 0, 0, 30000]


def test_decode_applies_exif_orientation(tmp_path):
    img = Image.new("RGB", (6, 4), (0, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6
    img.save(tmp_path / "r.jpg", exif=exif)
    arr, _ = decode_image(tmp_path / "r.jpg")
    assert arr.shape[:2] == (6, 4)


def test_add_file_is_content_addressed_and_idempotent(tmp_path):
    src = _half_red_half_blue(tmp_path / "src.png")
    store = AssetStore(tmp_path / "store")
    a = store.add_file(src)
    b = store.add_file(src)
    assert a == b and len(a) == 16 and int(a, 16) >= 0
    assert store.ids() == [a]
    assert store.path(a).read_bytes() == src.read_bytes() and store.path(a).suffix == ".png"
    assert len(list((tmp_path / "store").iterdir())) == 1
    assert store.add_bytes(src.read_bytes(), ".png") == a


def test_store_finds_existing_files_when_reopened(tmp_path):
    src = _half_red_half_blue(tmp_path / "src.png")
    a = AssetStore(tmp_path / "store").add_file(src)
    assert AssetStore(tmp_path / "store").ids() == [a]


def test_unknown_asset_is_a_key_error(tmp_path):
    with pytest.raises(KeyError):
        AssetStore(tmp_path / "store").path("deadbeefdeadbeef")


def test_size_alpha_and_mean_grey(tmp_path):
    store = AssetStore(tmp_path / "store")
    Image.new("RGB", (6, 4), (255, 0, 0)).save(tmp_path / "red.png")
    a = store.add_file(tmp_path / "red.png")
    assert store.size(a) == (6, 4) and not store.has_alpha(a)
    assert store.mean_grey(a) == pytest.approx(1 / 3, abs=1e-6)


def test_mip_levels_halve_and_average(tmp_path):
    store = AssetStore(tmp_path / "store")
    arr = np.zeros((8, 8, 3), np.uint8)
    arr[::2, ::2] = 255
    arr[1::2, 1::2] = 255
    Image.fromarray(arr).save(tmp_path / "check.png")
    a = store.add_file(tmp_path / "check.png")
    assert store.image(a).shape == (8, 8, 4)
    level1 = store.image(a, 1)
    assert level1.shape == (4, 4, 4)
    assert abs(int(level1[0, 0, 0]) - 128) <= 1 and level1[0, 0, 3] == 255
    assert store.image(a, 3).shape == (1, 1, 4)
    assert store.image(a, 9).shape == (1, 1, 4)
    assert store.image(a, 1) is level1


def test_image_extent_contain_fit():
    assert image_extent(200, 100, 1.0) == pytest.approx((1.0, 0.5))
    assert image_extent(100, 200, 2.0) == pytest.approx((0.5, 1.0))
    assert image_extent(300, 200, 1.5) == pytest.approx((1.5, 1.0))


def test_sample_returns_colours_inside_and_zero_outside(tmp_path, device):
    store = AssetStore(tmp_path / "store")
    aid = store.add_file(_half_red_half_blue(tmp_path / "src.png"))
    xy = torch.tensor([[[-0.5, 0.0], [0.5, 0.0], [1.5, 0.0]]], device=device)
    out = sample_image(store, aid, xy, 1.0, 0.01)
    assert out.shape == (1, 3, 4) and out.dtype == torch.float32 and out.device.type == device.type
    assert out[0, 0].tolist() == pytest.approx([1, 0, 0, 1], abs=0.01)
    assert out[0, 1].tolist() == pytest.approx([0, 0, 1, 1], abs=0.01)
    assert out[0, 2].tolist() == [0, 0, 0, 0]


def test_edge_pixels_keep_full_colour_and_alpha(tmp_path, device):
    store = AssetStore(tmp_path / "store")
    aid = store.add_file(_half_red_half_blue(tmp_path / "src.png"))
    xy = torch.tensor([[[-0.999, 0.999], [0.999, -0.999]]], device=device)
    out = sample_image(store, aid, xy, 1.0, 0.01)
    assert out[0, 0].tolist() == pytest.approx([1, 0, 0, 1], abs=0.01)
    assert out[0, 1].tolist() == pytest.approx([0, 0, 1, 1], abs=0.01)


def test_sample_of_a_16_bit_image_is_normalised(tmp_path, device):
    tifffile.imwrite(tmp_path / "g.tif", np.full((4, 4), 32768, np.uint16))
    store = AssetStore(tmp_path / "store")
    aid = store.add_file(tmp_path / "g.tif")
    out = sample_image(store, aid, torch.zeros(1, 1, 2, device=device), 1.0, 0.01)
    assert out[0, 0].tolist() == pytest.approx([0.5, 0.5, 0.5, 1.0], abs=1e-4)


def test_sample_far_outside_the_image_is_all_zero(tmp_path, device):
    store = AssetStore(tmp_path / "store")
    aid = store.add_file(_half_red_half_blue(tmp_path / "src.png"))
    xy = torch.full((3, 3, 2), 50.0, device=device)
    assert sample_image(store, aid, xy, 1.0, 0.01).abs().max() == 0


def test_minified_checkerboard_averages_to_grey(tmp_path, device):
    arr = np.zeros((1024, 1024), np.uint8)
    arr[::2, ::2] = 255
    arr[1::2, 1::2] = 255
    Image.fromarray(arr).save(tmp_path / "check.png")
    store = AssetStore(tmp_path / "store")
    aid = store.add_file(tmp_path / "check.png")
    centres = (torch.arange(8, device=device, dtype=torch.float32) + 0.5) / 4 - 1
    yy, xx = torch.meshgrid(centres, centres, indexing="ij")
    out = sample_image(store, aid, torch.stack([xx, yy], dim=-1), 1.0, 0.25)
    assert (out[..., :3] - 0.5).abs().max() <= 0.05 and (out[..., 3] == 1).all()


# ---- TIFF variants, cut-out edges, mip memory ----


def test_tiff_with_associated_alpha_is_unpremultiplied(tmp_path):
    data = np.zeros((4, 6, 4), np.uint8)
    data[...] = (100, 50, 25, 128)  # premultiplied form of (200, 100, 50) at alpha 128
    tifffile.imwrite(tmp_path / "pm.tif", data, photometric="rgb", extrasamples=["assocalpha"])
    arr, had_alpha = decode_image(tmp_path / "pm.tif")
    assert had_alpha and arr[1, 1, 3] == 128
    assert all(abs(int(arr[1, 1, c]) - want) <= 1 for c, want in enumerate((199, 100, 50)))


def test_one_bit_tiff_loads(tmp_path):
    bits = np.zeros((4, 6), bool)
    bits[:, 3:] = True
    tifffile.imwrite(tmp_path / "bits.tif", bits, photometric="minisblack")
    arr, _ = decode_image(tmp_path / "bits.tif")
    assert arr.shape == (4, 6, 4) and arr[0, 0, 0] == 0 and arr[0, 5, 0] == np.iinfo(arr.dtype).max


def test_tiff_orientation_tag_is_applied(tmp_path):
    data = np.zeros((4, 6, 3), np.uint8)
    data[0, 0] = (255, 0, 0)  # stored top-left
    tifffile.imwrite(tmp_path / "rot.tif", data, photometric="rgb", extratags=[(274, "H", 1, 6, True)])
    arr, _ = decode_image(tmp_path / "rot.tif")
    assert arr.shape[:2] == (6, 4)  # orientation 6: rotate 90 degrees clockwise to display
    assert arr[0, 3, :3].tolist() == [255, 0, 0]  # the stored top-left ends up top-right


def test_lzw_16_bit_rgb_tiff_keeps_16_bits(tmp_path):
    data = np.full((4, 6, 3), 40000, np.uint16)
    tifffile.imwrite(tmp_path / "lzw.tif", data, photometric="rgb", compression="lzw")
    arr, _ = decode_image(tmp_path / "lzw.tif")
    assert arr.dtype == np.uint16 and arr[1, 1, 0] == 40000


def test_cutout_edges_do_not_pick_up_the_hidden_colour(tmp_path, device):
    arr = np.zeros((8, 8, 4), np.uint8)
    arr[:, :4] = (255, 0, 0, 255)
    arr[:, 4:] = (0, 255, 0, 0)  # green hidden under alpha 0, as cut-outs often store
    Image.fromarray(arr).save(tmp_path / "cut.png")
    store = AssetStore(tmp_path / "store")
    aid = store.add_file(tmp_path / "cut.png")
    out = sample_image(store, aid, torch.tensor([[[0.0, 0.0]]], device=device), 1.0, 0.01)[0, 0]
    assert out.tolist() == pytest.approx([1.0, 0.0, 0.0, 0.5], abs=0.01)


def test_building_a_mip_level_does_not_balloon_memory(tmp_path):
    import tracemalloc

    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (2048, 2048, 4), dtype=np.uint8)).save(tmp_path / "big.png")
    store = AssetStore(tmp_path / "store")
    aid = store.add_file(tmp_path / "big.png")
    store.image(aid)  # level 0: 16 MiB
    tracemalloc.start()
    level1 = store.image(aid, 1)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert level1.shape == (1024, 1024, 4)
    assert peak <= 48 * 2**20  # about 300 MiB if the whole image were converted to float64 at once


def _halved_the_slow_way(arr):
    """Each 2x2 block averaged (alpha-weighted colour), odd edges repeated: what a mip level must hold."""
    h, w = arr.shape[:2]
    a = np.pad(arr.astype(np.float64), ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    blocks = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, 4)
    alpha = blocks[..., 3:4]
    total = alpha.sum(axis=(1, 3))
    rgb = np.where(total > 0, (blocks[..., :3] * alpha).sum(axis=(1, 3)) / np.maximum(total, 1e-12), blocks[..., :3].mean(axis=(1, 3)))
    return np.concatenate([rgb, total / 4], axis=2)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("opaque", [True, False])
def test_a_mip_level_averages_each_block_whatever_the_size_or_depth(dtype, opaque):
    from cppn_studio.assets.store import _halve

    rng = np.random.default_rng(3)
    full = np.iinfo(dtype).max
    arr = rng.integers(0, full, (131, 77, 4), dtype=dtype, endpoint=True)  # odd sides, and more rows than one strip
    arr[..., 3] = full if opaque else arr[..., 3]
    arr[:40, :40, 3] = full if opaque else 0  # a fully transparent patch keeps the plain average of its colours
    out = _halve(arr)
    assert out.shape == (66, 39, 4) and out.dtype == dtype
    assert np.abs(out.astype(np.float64) - _halved_the_slow_way(arr)).max() <= 1.0


def test_a_painted_mask_is_scaled_down_quickly():
    """Every brush stroke makes a new mask, whose smaller copies are built before it is shown again."""
    import time

    from cppn_studio.assets.store import _halve

    mask = np.full((1365, 2048, 4), 255, np.uint8)
    mask[400:900, 300:1500, :3] = 0

    def best(fn):
        times = []
        for _ in range(5):
            start = time.perf_counter()
            fn()
            times.append(time.perf_counter() - start)
        return min(times)

    yardstick = best(lambda: mask.astype(np.float32))  # one pass over the raster, timed on this machine
    # a slow (per-pixel Python) halving is hundreds of times the yardstick; shared CI runners measured 12x
    assert best(lambda: _halve(mask)) < 30 * yardstick


def test_content_box_is_the_part_of_the_image_that_is_not_transparent(tmp_path):
    arr = np.zeros((40, 100, 4), np.uint8)
    arr[10:20, 25:50] = 255  # an opaque block in a transparent image
    p = tmp_path / "cut.png"
    Image.fromarray(arr).save(p)
    store = AssetStore(tmp_path / "store")
    asset = store.add_file(p)
    assert store.content_box(asset) == pytest.approx((0.25, 0.25, 0.5, 0.5))

    opaque = tmp_path / "opaque.png"
    Image.new("RGB", (8, 4), (9, 9, 9)).save(opaque)
    assert store.content_box(store.add_file(opaque)) == (0.0, 0.0, 1.0, 1.0)

    empty = tmp_path / "empty.png"
    Image.fromarray(np.zeros((4, 4, 4), np.uint8)).save(empty)
    assert store.content_box(store.add_file(empty)) is None


def test_a_made_raster_is_written_off_the_callers_thread(tmp_path, monkeypatch):
    """A painted raster is usable at once; its PNG is written behind, and is there whenever asked for."""
    import threading

    saved_on = []
    real_save = Image.Image.save

    def save(self, *args, **kwargs):
        saved_on.append(threading.get_ident())
        return real_save(self, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", save)
    store = AssetStore(tmp_path / "store")
    grey = (np.arange(40 * 30) % 251).astype(np.uint8).reshape(30, 40)
    rgba = np.dstack([grey, grey[::-1], grey[:, ::-1], np.full_like(grey, 200)])
    a, b = store.add_array(grey), store.add_array(rgba)
    assert store.image(a)[..., 0].tolist() == grey.tolist() and store.image(a)[..., 3].min() == 255
    assert store.image(b).tolist() == rgba.tolist() and store.has_alpha(b) and not store.has_alpha(a)
    assert store.add_array(grey.copy()) == a and store.add_array(grey.reshape(40, 30)) != a  # the content, shape and all
    assert sorted(store.ids()) == sorted({a, b, store.add_array(grey.reshape(40, 30))})
    assert np.asarray(Image.open(store.path(a))).tolist() == grey.tolist()
    assert np.asarray(Image.open(store.path(b))).tolist() == rgba.tolist()
    assert saved_on and threading.get_ident() not in saved_on
    store.flush()
    assert sorted(AssetStore(tmp_path / "store").ids()) == sorted(store.ids())
    store.remove(b)
    assert not (tmp_path / "store" / f"{b}.png").exists() and b not in store.ids()


def test_a_raster_removed_while_it_is_written_leaves_no_file(tmp_path):
    store = AssetStore(tmp_path / "store")
    for i in range(5):
        store.remove(store.add_array(np.full((300, 400), i, np.uint8)))
    store.flush()
    assert list((tmp_path / "store").iterdir()) == []


def test_a_made_raster_keeps_its_id_when_stored_again(tmp_path):
    """A painted raster is named for its pixels: added again from its file (a project reopened, a
    layer pasted from another project), it keeps that name."""
    store = AssetStore(tmp_path / "a")
    made = store.add_array(np.full((6, 9), 77, np.uint8))
    again = AssetStore(tmp_path / "b")
    assert again.add_bytes(store.path(made).read_bytes(), ".png", made) == made
    assert AssetStore(tmp_path / "c").add_file(store.path(made), made) == made
    assert again.add_bytes(b"not an id", ".png", "../../x") != "../../x"  # only a store id is kept
