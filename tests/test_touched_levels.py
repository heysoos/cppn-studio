"""After an edit, a raster's coarser copies (levels) are redone only where the edit changed it. They
must be, byte for byte, what halving the whole raster gives, and an older raster's must not change."""

import numpy as np
import pytest

from cppn_studio.app.session import Session
from cppn_studio.assets import store as store_module
from cppn_studio.assets.store import AssetStore, _halve


def whole(raster: np.ndarray) -> list[np.ndarray]:
    """Every level down to one pixel, each the whole of the last one halved."""
    levels = [raster]
    while max(levels[-1].shape[:2]) > 1:
        levels.append(_halve(levels[-1]))
    return levels


def check(store: AssetStore, asset: str) -> None:
    levels = whole(store.image(asset))
    for n, want in enumerate(levels):
        got = store.image(asset, n)
        assert got.shape == want.shape and got.dtype == want.dtype and np.array_equal(got, want), f"level {n} of {store.size(asset)}"


@pytest.fixture
def halved(monkeypatch):
    """The rows each call of _halve worked out, as (rows done, rows in all)."""
    calls, real = [], store_module._halve_rows

    def counted(arr, out, o0, o1, *rest):
        calls.append((out.shape[0], o1 - o0))
        return real(arr, out, o0, o1, *rest)

    monkeypatch.setattr(store_module, "_halve_rows", counted)
    return calls


SIZES = [(700, 500), (501, 333), (1, 900), (900, 1), (2, 2), (1, 1), (3, 1025), (1025, 3), (129, 257), (128, 128), (17, 11), (64, 2000)]


def changed(rng, raster: np.ndarray, how: str) -> np.ndarray:
    out = raster.copy()
    h, w = out.shape[:2]
    y0, x0 = int(rng.integers(h)), int(rng.integers(w))
    y1, x1 = int(rng.integers(y0, h)) + 1, int(rng.integers(x0, w)) + 1
    box = {
        "box": (slice(y0, y1), slice(x0, x1)), "row": (slice(y0, y0 + 1), slice(None)), "column": (slice(None), slice(x0, x0 + 1)),
        "pixel": (slice(y0, y0 + 1), slice(x0, x0 + 1)), "top": (slice(0, 1), slice(None)), "bottom": (slice(h - 1, h), slice(None)),
        "corner": (slice(h - 1, h), slice(w - 1, w)), "all": (slice(None), slice(None)), "none": (slice(0, 0), slice(None)),
    }[how]
    if rng.random() < 0.3 and out.ndim == 3:
        out[box + (3,)] = 0  # erased
    else:
        out[box] = rng.integers(0, 256, out[box].shape, np.uint8)
    return out


@pytest.mark.parametrize("grey", [False, True], ids=["pixels", "mask"])
@pytest.mark.parametrize("size", SIZES)
def test_every_level_is_the_whole_raster_halved(tmp_path, size, grey):
    rng, store = np.random.default_rng(sum(size) + grey), AssetStore(tmp_path)
    hows = ["box", "row", "column", "pixel", "top", "bottom", "corner", "all", "none"]
    for start in ("clear", "opaque", "noise"):
        h, w = size
        raster = np.zeros((h, w, 4), np.uint8) if start == "clear" else np.full((h, w, 4), 255, np.uint8) if start == "opaque" else rng.integers(0, 256, (h, w, 4), np.uint8)
        raster = raster[..., 0] if grey else raster
        asset, made = store.add_array(raster), []
        for k in range(14):
            made.append((asset, raster))
            if k % 5 == 4:  # as after an undo: the next edit starts from an older raster
                asset, raster = made[int(rng.integers(len(made)))]
            if rng.random() < 0.7:  # the others are edited again before anything looked at their levels
                check(store, asset)
            raster = changed(rng, raster, hows[k % len(hows)] if k < len(hows) else "box")
            asset = store.add_array(raster, parent=asset)
        for asset, raster in made:  # none was written into by an edit made after it
            assert np.array_equal(store.image(asset)[..., 0] if grey else store.image(asset), raster)
            check(store, asset)


def test_only_the_touched_rows_are_halved(tmp_path, halved):
    store = AssetStore(tmp_path)
    raster = np.random.default_rng(1).integers(0, 256, (2048, 300, 4), np.uint8)
    first = store.add_array(raster)
    store.image(first, 2)
    raster = raster.copy()
    raster[1000:1010, 5:9] = 7
    halved.clear()
    second = store.add_array(raster, parent=first)
    store.image(second, 1)
    assert halved == [(1024, 64)]
    third = raster.copy()  # edited again before level 2 was asked for: what the first raster has still serves
    third[1005] = 9
    halved.clear()
    third = store.add_array(third, parent=second)
    store.image(third, 2)
    assert sum(rows for _, rows in halved) == 64 + 64
    check(store, third)


@pytest.mark.parametrize("why", ["no parent", "never looked at", "removed", "another size", "another depth"])
def test_without_a_raster_to_start_from_all_of_it_is_halved(tmp_path, halved, why):
    store, rng = AssetStore(tmp_path), np.random.default_rng(2)
    raster = rng.integers(0, 256, (400, 300, 4), np.uint8)
    old = raster if why != "another size" else raster[:, :-2]
    parent = store.add_array(old if why != "another depth" else raster.astype(np.uint16) * 257)
    if why != "never looked at":
        store.image(parent, 3)
    if why == "removed":
        store.remove(parent)
    after = raster.copy()
    after[3, 3] = 1
    halved.clear()
    asset = store.add_array(after, parent=None if why == "no parent" else parent)
    store.image(asset, 1)
    assert sum(rows for _, rows in halved) == 200
    check(store, asset)


@pytest.mark.parametrize("on", ["layer", "mask"])
def test_strokes_fills_and_undo_in_the_app(device, tmp_path, on, halved):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 90, "height_px": 60}})
    rng, store = np.random.default_rng(5), s.ctx.assets
    layer = s.apply({"op": "add_pixels"} if on == "layer" else {"op": "add_cppn"})
    s.apply({"op": "fill", "id": layer, "on": on, "colour": "#808080"})
    asset = lambda: (lambda l: l.asset if on == "layer" else l.mask.asset)(next(l for l in s.doc.layers if l.id == layer))  # noqa: E731
    check(store, asset())
    seen, partly = {asset()}, 0
    for k in range(12):
        x, y = float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-1, 1))
        if k % 4 == 3:
            cmd = {"op": "clear" if k == 7 else "fill", "colour": "#20c040", "selection": {"shape": "ellipse", "box": [x, y, x + 0.3, y + 0.2]}}
        else:
            cmd = {"op": "paint", "points": [[x, y], [x + 0.2, y + 0.1]], "size": float(rng.uniform(0.005, 0.4)), "erase": bool(k % 2), "colour": "#c02040", "seed": k, "tip": {"hardness": 0.5}}
        size = store.size(asset())
        halved.clear()
        s.apply({**cmd, "id": layer, "on": on})
        new = asset() not in seen and store.size(asset()) == size  # (a raster that grew is halved whole)
        partly += new
        store.image(asset(), 1)
        if new:
            assert sum(rows for _, rows in halved) < 683  # not all of it
        check(store, asset())
        seen.add(asset())
        if k % 5 == 2:
            s.undo()
            check(store, asset())
        if k % 5 == 3:
            s.redo()
            check(store, asset())
    assert partly > 8
    for one in seen:
        check(store, one)
