import json

import tifffile

import cppn_studio.cli as cli
import cppn_studio.render.bench
from cppn_studio.cli import main
from cppn_studio.render.bench import load_calibration


def _new(tmp_path, *extra):
    p = tmp_path / "a.cppn"
    assert main(["new", str(p), "--width", "300", "--height", "200", "--layers", "2", "--preset", "tiny", *extra]) == 0
    return p


def test_new_info_export_end_to_end(tmp_path, capsys):
    p, out = _new(tmp_path), tmp_path / "a.tif"
    assert main(["info", str(p)]) == 0
    printed = capsys.readouterr().out
    assert "300 x 200" in printed and "Layer 1" in printed and "screen" in printed
    assert main(["export", str(p), str(out), "--tile", "64"]) == 0
    assert tifffile.imread(out).shape == (200, 300, 3)
    assert "20/20" in capsys.readouterr().out


def test_new_is_reproducible_from_its_seed(tmp_path):
    a, b = tmp_path / "a.cppn", tmp_path / "b.cppn"
    for p in (a, b):
        assert main(["new", str(p), "--width", "60", "--height", "40", "--seed", "7", "--preset", "tiny"]) == 0
        assert main(["export", str(p), str(p.with_suffix(".tif")), "--tile", "64"]) == 0
    assert (tifffile.imread(a.with_suffix(".tif")) == tifffile.imread(b.with_suffix(".tif"))).all()


def test_new_creates_missing_folders(tmp_path):
    p = tmp_path / "deep" / "a.cppn"
    assert main(["new", str(p), "--width", "60", "--height", "40", "--preset", "tiny"]) == 0
    assert p.is_file()


def test_export_by_print_size(tmp_path):
    p, out = _new(tmp_path), tmp_path / "print.tif"
    assert main(["export", str(p), str(out), "--print", "3x2", "--dpi", "100", "--tile", "64"]) == 0
    with tifffile.TiffFile(out) as tif:
        page = tif.pages[0]
        num, den = page.tags["XResolution"].value
        assert page.shape == (200, 300, 3) and num / den == 100


def test_export_by_width_alone_keeps_the_aspect(tmp_path):
    p, out = _new(tmp_path), tmp_path / "half.tif"
    assert main(["export", str(p), str(out), "--width", "150", "--tile", "64"]) == 0
    assert tifffile.imread(out).shape == (100, 150, 3)


def test_export_png_with_alpha_and_supersampling(tmp_path):
    p, out = _new(tmp_path), tmp_path / "a.png"
    assert main(["export", str(p), str(out), "--format", "png8", "--alpha", "--supersample", "2", "--tile", "64"]) == 0
    from PIL import Image

    with Image.open(out) as img:
        assert img.mode == "RGBA" and img.size == (300, 200)


def test_export_layers_dir(tmp_path):
    p, out, layers = _new(tmp_path), tmp_path / "a.tif", tmp_path / "layers"
    assert main(["export", str(p), str(out), "--tile", "64", "--layers-dir", str(layers)]) == 0
    manifest = json.loads((layers / "manifest.json").read_text())
    assert len(manifest) == 2 and (layers / manifest[0]["file"]).is_file()


def test_missing_project_is_a_user_error(tmp_path, capsys):
    assert main(["info", str(tmp_path / "nope.cppn")]) == 2
    assert "nope.cppn" in capsys.readouterr().err


def test_unknown_preset_is_a_user_error(tmp_path, capsys):
    assert main(["new", str(tmp_path / "a.cppn"), "--width", "60", "--height", "40", "--preset", "nonsense"]) == 2
    assert "nonsense" in capsys.readouterr().err and not (tmp_path / "a.cppn").exists()


def test_bad_export_size_is_a_user_error(tmp_path, capsys):
    p = _new(tmp_path)
    assert main(["export", str(p), str(tmp_path / "x.tif"), "--width", "300", "--height", "300"]) == 2
    assert "aspect" in capsys.readouterr().err
    assert main(["export", str(p), str(tmp_path / "x.tif"), "--print", "banana"]) == 2
    assert "print" in capsys.readouterr().err


def test_bench_prints_rates_and_save_writes_calibration(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CPPN_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(cppn_studio.render.bench, "bench_table", lambda device: {"preset": 3.0e6, "wide": 2.0e5, "small": 4.0e7})
    assert main(["bench"]) == 0
    assert load_calibration(tmp_path) is None
    out = capsys.readouterr().out
    assert "preset" in out and "wide" in out and "small" in out
    assert main(["bench", "--save"]) == 0
    assert load_calibration(tmp_path) > 0
