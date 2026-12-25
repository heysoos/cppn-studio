"""The package PyPI gets: it carries the built UI and the app's own files, and says what it is."""

import shutil
import subprocess
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "cppn_studio" / "app" / "static"


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    if not (STATIC / "index.html").is_file():
        pytest.skip("the UI is not built (npm run build in frontend)")
    if shutil.which("uv") is None:
        pytest.skip("uv is not installed")
    out = tmp_path_factory.mktemp("dist")
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(out), str(ROOT)], check=True, capture_output=True)
    (path,) = out.glob("*.whl")
    with zipfile.ZipFile(path) as z:
        return z.namelist()


def test_the_wheel_carries_the_built_ui_without_source_maps(wheel):
    assert "cppn_studio/app/static/index.html" in wheel
    assert any(n.startswith("cppn_studio/app/static/assets/") and n.endswith(".js") for n in wheel)
    assert not any(n.endswith(".map") for n in wheel)


def test_the_wheel_carries_the_apps_own_files(wheel):
    for name in ("cppn_studio/app/cppn-studio.ico", "cppn_studio/app/splash.jpg", "cppn_studio/net/trained_presets.json",
                 "cppn_studio/effects/blur/effect.glsl", "cppn_studio/effects/blur/icon.svg"):
        assert name in wheel
    assert any(n.endswith("/LICENSE") or n.endswith("licenses/LICENSE") for n in wheel)


def test_the_project_says_what_it_is():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["readme"] == "README.md"
    assert project["license-files"] == ["LICENSE", "THIRD_PARTY_LICENSES.txt"]
    assert project["authors"]
    assert {"Source", "Issues", "Changelog"} <= set(project["urls"])
    torch = next(d for d in project["dependencies"] if d.startswith("torch"))
    assert "==" not in torch  # a range, so it installs beside other things that need PyTorch
