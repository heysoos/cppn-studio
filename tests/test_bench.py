import pytest

from cppn_studio.document.model import ImageInputSpec, NetworkSpec
from cppn_studio.render.bench import (
    BENCH_SHAPES,
    DEFAULT_MADS_PER_SEC,
    app_home,
    bench_table,
    cost_units,
    load_calibration,
    mads_per_sec_from,
    measure_px_per_sec,
    px_per_sec,
    save_calibration,
)


def test_cost_units_counts_every_linear():
    spec = NetworkSpec(widths=[512, 128], z_dim=16)  # 3 inputs, rgb
    assert cost_units(spec) == 3 * 512 + 16 * 512 + 512 * 128 + 128 * 3


def test_cost_units_sine():
    spec = NetworkSpec(widths=[64, 32], z_dim=4, activation="sine", output="rgb", alpha=True)
    assert cost_units(spec) == (3 + 4) * 64 + 64 * 32 + 32 * 4


def test_cost_units_fourier():
    spec = NetworkSpec(widths=[64, 32], z_dim=4, fourier=True, fourier_dim=16, output="mono")
    assert cost_units(spec) == 3 * 16 + 2 * 16 * 64 + 4 * 64 + 64 * 32 + 32 * 1


def test_px_per_sec_divides_by_cost():
    spec = NetworkSpec(widths=[512, 128], z_dim=16)
    assert px_per_sec(spec, 1e9) == pytest.approx(1e9 / cost_units(spec))
    assert DEFAULT_MADS_PER_SEC > 0


def test_measure_returns_a_positive_rate(device):
    assert measure_px_per_sec(NetworkSpec(widths=[32, 16], z_dim=4), device, n_px=4096, repeats=1) > 0


def test_measure_handles_image_inputs_without_assets(device):
    spec = NetworkSpec(widths=[32, 16], z_dim=4, image_inputs=[ImageInputSpec(asset="none")])
    assert measure_px_per_sec(spec, device, n_px=4096, repeats=1) > 0


def test_bench_table_covers_every_shape(device):
    table = bench_table(device, n_px=2048)
    assert set(table) == set(BENCH_SHAPES) and all(rate > 0 for rate in table.values())


def test_mads_per_sec_is_the_median_over_shapes():
    table = {"preset": 10.0, "wide": 1.0, "small": 100.0}
    products = sorted(table[name] * cost_units(NetworkSpec(widths=BENCH_SHAPES[name])) for name in table)
    assert mads_per_sec_from(table) == pytest.approx(products[1])


def test_calibration_roundtrip(tmp_path):
    assert load_calibration(tmp_path) is None
    save_calibration(tmp_path / "nested", 1.5e11)
    assert load_calibration(tmp_path / "nested") == 1.5e11


def test_corrupt_calibration_is_ignored(tmp_path):
    (tmp_path / "bench.json").write_text("{not json")
    assert load_calibration(tmp_path) is None


def test_app_home_honours_env(monkeypatch, tmp_path):
    monkeypatch.setenv("CPPN_STUDIO_HOME", str(tmp_path / "home"))
    assert app_home() == tmp_path / "home"


def test_app_home_is_cppn_studio(monkeypatch, tmp_path):
    monkeypatch.delenv("CPPN_STUDIO_HOME")
    monkeypatch.delenv("CPPN_MAKER_HOME", raising=False)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    assert app_home() == tmp_path / ".cppn-studio"


def test_app_home_keeps_the_old_cppn_studio_folder(monkeypatch, tmp_path):
    """Settings, presets and recovery copies from before the rename stay where they are."""
    monkeypatch.delenv("CPPN_STUDIO_HOME")
    monkeypatch.delenv("CPPN_MAKER_HOME", raising=False)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    (tmp_path / ".cppn-maker").mkdir()
    assert app_home() == tmp_path / ".cppn-maker"
    (tmp_path / ".cppn-studio").mkdir()
    assert app_home() == tmp_path / ".cppn-studio"


def test_app_home_honours_the_old_env(monkeypatch, tmp_path):
    monkeypatch.delenv("CPPN_STUDIO_HOME")
    monkeypatch.setenv("CPPN_MAKER_HOME", str(tmp_path / "old"))
    assert app_home() == tmp_path / "old"
