import importlib.util
import zipfile
from pathlib import Path

import cppn_studio

ROOT = Path(__file__).resolve().parents[1]


def _release():
    spec = importlib.util.spec_from_file_location("make_release", ROOT / "scripts" / "make_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_zip_has_the_source_and_the_built_ui(tmp_path):
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<html></html>")
    (static / "assets" / "app.js").write_text("// built")

    out = _release().make_release(ROOT, static, tmp_path)

    top = f"cppn-studio-{cppn_studio.__version__}/"
    assert out.name == f"cppn-studio-{cppn_studio.__version__}.zip"
    names = set(zipfile.ZipFile(out).namelist())
    assert top + "pyproject.toml" in names
    assert top + "uv.lock" in names
    assert top + "src/cppn_studio/cli.py" in names
    assert top + "src/cppn_studio/app/static/index.html" in names
    assert top + "src/cppn_studio/app/static/assets/app.js" in names
    assert not any(n.startswith(tuple(top + d for d in ("saves/", "target_images/", "frontend/node_modules/"))) for n in names)


def test_release_refuses_without_a_built_ui(tmp_path):
    try:
        _release().make_release(ROOT, tmp_path / "missing", tmp_path)
    except SystemExit as e:
        assert "npm run build" in str(e)
    else:
        raise AssertionError("expected it to stop")


def test_release_notes_are_this_versions_changelog_section(tmp_path):
    (tmp_path / "CHANGELOG.md").write_text("# Changes\n\n## 0.3.0\n\nNew.\n\n## 0.2.0\n\nOld.\n", encoding="utf-8")
    assert _release().release_notes(tmp_path, "0.3.0") == "New."
    assert _release().release_notes(tmp_path, "0.2.0") == "Old."


def test_release_refuses_a_tag_that_is_not_the_version():
    import pytest

    release = _release()
    release.check_tag(ROOT, f"v{cppn_studio.__version__}")
    with pytest.raises(SystemExit):
        release.check_tag(ROOT, "v9.9.9")
