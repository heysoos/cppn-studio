"""Projects saved by every released version still open and look as they did.

tests/fixtures/old_projects/<version>/ holds a small project (64x48: two CPPN layers, a mask from
an image, an image layer with a transform, a paint stroke, 3 steps of training, and what that
version had: colour settings or effects, a fill layer, a hand-edited weight) made with that
version's own code, and `project.png`, which that version's own `export` drew from it.

The picture must match to the PNG's rounding (max 2 of 255, mean 0.1): the engine is the same
maths on the same stored weights, so anything more is a change in how an old file looks.

Intentional exceptions:
- 0.1.0 `project-hsv`: networks with HSV output changed in 0.2.0 (the hue wraps round the colour
  wheel). Its picture was drawn by 0.2.0, the first version with today's HSV, from the same file.
- 0.2.2 `project-text` has a text layer, whose letters depend on the fonts installed: it only has
  to open and draw, not match pixel for pixel."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cppn_studio.app.session import Session
from cppn_studio.cli import main
from cppn_studio.document.model import CPPNLayer, ImageLayer, TextLayer

ROOT = Path(__file__).parent / "fixtures" / "old_projects"
PROJECTS = sorted(p for p in ROOT.glob("*/*.cppn") if p.stem != "project-text")
MAX_DIFF, MEAN_DIFF = 2, 0.1


def _id(path: Path) -> str:
    return f"{path.parent.name}-{path.stem}"


def _picture(path: Path, out: Path) -> np.ndarray:
    main(["export", str(path), str(out), "--width", "64", "--format", "png8"])
    return np.asarray(Image.open(out)).astype(int)


def test_there_is_a_project_from_every_release():
    assert {p.parent.name for p in ROOT.glob("*/project.cppn")} == {"0.1.0", "0.1.1", "0.2.0", "0.2.1", "0.2.2"}


@pytest.mark.parametrize("path", PROJECTS, ids=_id)
def test_an_old_project_draws_the_picture_its_own_version_drew(path, tmp_path):
    made = _picture(path, tmp_path / "now.png")
    then = np.asarray(Image.open(path.with_suffix(".png"))).astype(int)
    assert made.shape == then.shape
    diff = np.abs(made - then)
    assert diff.max() <= MAX_DIFF and diff.mean() <= MEAN_DIFF, f"max {diff.max()}, mean {diff.mean():.3f}"


@pytest.mark.parametrize("path", PROJECTS, ids=_id)
def test_an_old_project_opens_with_its_layers_and_is_not_an_edit(path, device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=1)
    s.open(path)
    kinds = [type(l) for l in s.doc.layers]
    assert kinds.count(CPPNLayer) >= 2 and ImageLayer in kinds
    assert (s.doc.canvas.width_px, s.doc.canvas.height_px) == (64, 48)
    assert not s._undo and not s.dirty
    trained = [l for l in s.doc.layers if isinstance(l, CPPNLayer) and l.trained_steps]
    assert trained and trained[0].trained_steps == 3


def test_an_old_project_can_be_edited_undone_and_saved_again(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=1)
    s.open(ROOT / "0.2.2" / "project.cppn")
    first = s.doc.layers[0].id
    before = s.doc.layers[0].opacity
    s.apply({"op": "set_layer", "id": first, "props": {"opacity": 0.3}})
    assert s.undo() and s.doc.layers[0].opacity == before
    again = tmp_path / "again.cppn"
    s.save(again)
    other = Session(device, tmp_path / "work2", tmp_path / "home2", seed=1)
    other.open(again)
    assert [l.id for l in other.doc.layers] == [l.id for l in s.doc.layers]


def test_a_0_2_2_project_with_text_opens_and_draws(device, tmp_path):
    path = ROOT / "0.2.2" / "project-text.cppn"
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=1)
    s.open(path)
    assert any(isinstance(l, TextLayer) and l.text == "Hi" for l in s.doc.layers)
    assert _picture(path, tmp_path / "t.png").shape == (48, 64, 3)
