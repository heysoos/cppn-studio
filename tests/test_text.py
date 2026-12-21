"""Text layers: fonts found on the computer, laying text out, drawing it sharp at any resolution,
the commands that make and edit it, saving, and rasterizing."""

import dataclasses
import json
import math
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from cppn_studio.app.session import CommandError, Session, render_key
from cppn_studio.document.model import Canvas, Document, ImageLayer, TextLayer, Transform
from cppn_studio.document.serialize import DocumentError, doc_from_json, doc_to_json, validate
from cppn_studio.factory import new_text_layer
from cppn_studio.net.coords import canvas_region
from cppn_studio.render.layer import render_layer
from cppn_studio.text import fonts as fonts_mod
from cppn_studio.text.fonts import FontIndex, set_default_index
from cppn_studio.text.layout import layout
from cppn_studio.text.metrics import font_metrics, kern
from cppn_studio.text.ops import text_name

SYSTEM = Path(r"C:\Windows\Fonts")
FILES = ("arial.ttf", "arialbd.ttf", "ariali.ttf", "times.ttf")
pytestmark = pytest.mark.skipif(not all((SYSTEM / f).exists() for f in FILES), reason="needs Arial and Times New Roman")


@pytest.fixture(scope="module")
def font_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("fonts")
    for f in FILES:
        shutil.copy(SYSTEM / f, d / f)
    return d


@pytest.fixture(autouse=True)
def index(font_dir, tmp_path):
    idx = FontIndex([font_dir], tmp_path / "fonts.json")
    set_default_index(idx)
    yield idx
    set_default_index(None)


def arial(index):
    return index.resolve("Arial", "Regular")[0]


# ------------------------------------------------------------------ fonts


def test_fonts_are_named_from_their_own_name_tables(index):
    faces = index.faces()
    names = {(f.family, f.style) for f in faces}
    assert {("Arial", "Regular"), ("Arial", "Bold"), ("Arial", "Italic"), ("Times New Roman", "Regular")} <= names
    bold = next(f for f in faces if f.style == "Bold")
    assert bold.weight == 700 and not bold.italic
    assert next(f for f in faces if f.style == "Italic").italic
    assert len({f.id for f in faces}) == len(faces)
    assert index.by_id(bold.id) == bold


def test_a_second_scan_reads_only_new_files(font_dir, tmp_path, monkeypatch):
    first = FontIndex([font_dir], tmp_path / "cache.json").faces()
    monkeypatch.setattr(fonts_mod, "read_faces", lambda path: pytest.fail(f"read {path} again"))
    assert FontIndex([font_dir], tmp_path / "cache.json").faces() == first


def test_a_missing_style_or_family_falls_back_and_says_so(index):
    face, exact = index.resolve("arial", "bold")
    assert (face.family, face.style, exact) == ("Arial", "Bold", True)
    face, exact = index.resolve("Arial", "Condensed Black")
    assert (face.style, exact) == ("Regular", False)
    face, exact = index.resolve("No Such Font", "Regular")
    assert (face.family, face.style, exact) == ("Arial", "Regular", False)


def test_metrics_and_kerning_come_from_the_font(index):
    m = font_metrics(arial(index))
    assert m["upm"] == 2048 and m["ascender"] > 0 > m["descender"]
    assert m["advances"][str(ord("A"))] == 1366
    assert kern(m, "A", "V") < 0
    assert kern(m, "A", "A") == 0
    json.dumps(m)  # sent to the UI as it is


# ------------------------------------------------------------------ layout


def lay(index, text, **kw):
    return layout(text, font_metrics(arial(index)), 72.0, **{"size": 100.0, **kw})


def test_point_text_starts_centres_or_ends_at_the_origin(index):
    left = lay(index, "Hello")
    assert left.lines[0].x == 0 and left.lines[0].y == 0 and left.glyphs[0].x == 0
    w = left.lines[0].width
    centre = lay(index, "Hello", align="center").lines[0]
    right = lay(index, "Hello", align="right").lines[0]
    assert centre.x == pytest.approx(-w / 2) and right.x == pytest.approx(-w)


def test_kerning_tracking_and_scale_change_the_spacing(index):
    plain = lay(index, "AV", kerning=False).lines[0].width
    assert lay(index, "AV").lines[0].width < plain
    assert lay(index, "AV", kerning=False, tracking=100).lines[0].width == pytest.approx(plain + 10)
    assert lay(index, "AV", kerning=False, hscale=2.0).lines[0].width == pytest.approx(2 * plain)


def test_lines_follow_the_leading(index):
    two = lay(index, "a\nb")
    assert [l.y for l in two.lines] == pytest.approx([0, 120])  # auto: 120% of the size
    assert [l.y for l in lay(index, "a\nb", leading=150).lines] == pytest.approx([0, 150])
    assert [(l.start, l.end) for l in lay(index, "ab\n\ncd").lines] == [(0, 2), (3, 3), (4, 6)]


def test_paragraph_text_wraps_at_spaces_inside_its_box(index):
    text = "the quick brown fox jumps over the lazy dog"
    out = lay(index, text, box=[600, 2000])
    assert len(out.lines) > 1
    for line in out.lines:
        assert line.width <= 600 + 1e-6
        assert line.start == 0 or text[line.start - 1] == " "  # broke after a space
    assert out.lines[0].y == pytest.approx(out.ascent)  # the first baseline hangs from the top
    assert "".join(text[l.start : l.end] for l in out.lines) == text


def test_a_word_wider_than_the_box_breaks_between_letters(index):
    out = lay(index, "WWWWWWWWWW", box=[300, 2000])
    assert len(out.lines) > 2 and all(l.width <= 300 for l in out.lines)


def test_justified_lines_fill_the_box_but_the_last_does_not(index):
    out = lay(index, "the quick brown fox jumps over the lazy dog", box=[600, 2000], align="justify")
    assert all(l.width == pytest.approx(600) for l in out.lines[:-1])
    assert out.lines[-1].width < 600


def test_lines_that_do_not_fit_the_box_are_not_drawn(index):
    out = lay(index, "one\ntwo\nthree", box=[1000, 250])
    assert [l.visible for l in out.lines] == [True, True, False]
    assert {g.index for g in out.glyphs} == set(range(0, 7)) - {3}


def test_a_box_too_short_for_its_text_overflows_and_fit_shows_every_line(index):
    out = lay(index, "one\ntwo\nthree", box=[1000, 250])
    assert out.overflow
    assert out.fit == pytest.approx(out.lines[-1].y + out.descent)
    grown = lay(index, "one\ntwo\nthree", box=[1000, out.fit])
    assert not grown.overflow and all(l.visible for l in grown.lines)
    assert {g.index for g in grown.glyphs} == set(range(13)) - {3, 7}  # the hidden text comes back
    assert not lay(index, "one\ntwo").overflow  # point text never overflows
    assert lay(index, "one\ntwo").fit == pytest.approx(lay(index, "one\ntwo", box=[1000, 1000]).fit)


def test_all_caps_draws_capitals_and_keeps_the_text(index):
    out = lay(index, "abc", caps=True)
    assert [g.ch for g in out.glyphs] == ["A", "B", "C"]


def test_carets_sit_between_the_characters(index):
    line = lay(index, "AVA").lines[0]
    assert len(line.carets) == 4 and line.carets[0] == 0 and line.carets[-1] == pytest.approx(line.width)
    assert line.carets == sorted(line.carets)


# ------------------------------------------------------------------ rendering

CANVAS = Canvas(200, 100, dpi=72.0)


def text_layer(**kw) -> TextLayer:
    return new_text_layer("t", **{"text": "H", "size": 60.0, "color": "#ffffff", **kw})


def draw(layer, canvas=CANVAS, scale=1, ctx=None):
    region = canvas_region(canvas, canvas.width_px * scale, canvas.height_px * scale)
    return render_layer(layer, canvas, region, ctx)


def ink_box(alpha, at=0.5):
    ys, xs = torch.nonzero(alpha > at, as_tuple=True)
    return xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1


def test_glyphs_are_drawn_at_the_resolution_rendered_not_scaled_up(ctx):
    layer = text_layer(text="Hxo", transform=Transform(tx=-1.0, ty=0.3))
    low = draw(layer, ctx=ctx)[..., 3]
    high = draw(layer, scale=4, ctx=ctx)[..., 3]
    # the same picture: the sharp one averaged down matches
    down = F.avg_pool2d(high[None, None], 4)[0, 0]
    assert (down - low).abs().mean() < 0.02
    # and sharp: as many soft edge pixels as the edges are long, where a bitmap scaled up would
    # smear each across 4
    soft = lambda a: ((a > 0.1) & (a < 0.9)).sum().item()
    upscaled = F.interpolate(low[None, None], scale_factor=4, mode="bilinear", align_corners=False)[0, 0]
    assert soft(high) < 0.5 * soft(upscaled)


def test_point_text_sits_on_its_baseline_at_the_origin(ctx):
    alpha = draw(text_layer(text="H", align="left"), ctx=ctx)[..., 3]
    x0, y0, x1, y1 = ink_box(alpha)
    # the origin is the canvas centre (100, 50): H starts just right of it and stands on it
    assert 100 <= x0 <= 106 and y1 == 50
    alpha = draw(text_layer(text="HH", align="center"), ctx=ctx)[..., 3]
    x0, _, x1, _ = ink_box(alpha)
    assert abs((x0 + x1) / 2 - 100) <= 1.5
    alpha = draw(text_layer(text="H", align="right"), ctx=ctx)[..., 3]
    assert 94 <= ink_box(alpha)[2] <= 100


def test_colour_and_opacity_of_the_type(ctx):
    rgba = draw(text_layer(color="#ff800080"), ctx=ctx)
    inside = rgba[rgba[..., 3] > 0.49]
    assert inside[:, :3].mean(0).tolist() == pytest.approx([1, 128 / 255, 0], abs=1e-3)
    assert inside[:, 3].max().item() == pytest.approx(128 / 255, abs=1e-3)


@pytest.mark.parametrize("position", ["outside", "center", "inside"])
def test_a_stroke_outlines_the_letters(ctx, position):
    tall = Canvas(200, 200, dpi=72.0)
    plain = draw(text_layer(text="I", size=120.0, transform=Transform(ty=0.4)), canvas=tall, ctx=ctx)
    stroked = draw(text_layer(text="I", size=120.0, transform=Transform(ty=0.4), color="#0000ff", stroke_color="#ff0000", stroke_width=3.0, stroke_position=position), canvas=tall, ctx=ctx)
    a0, a1 = plain[..., 3], stroked[..., 3]
    x0, y0, x1, y1 = ink_box(a0)
    row = (y0 + y1) // 2
    edge_out, edge_in, middle = x0 - 1, x0 + 1, (x0 + x1) // 2
    red = lambda x: stroked[row, x, 0].item() > 0.9 and stroked[row, x, 3].item() > 0.9
    blue = lambda x: stroked[row, x, 2].item() > 0.9 and stroked[row, x, 3].item() > 0.9
    assert blue(middle)  # the stem is wider than the stroke
    if position == "outside":
        assert red(edge_out) and blue(edge_in) and (a1 > 0.5).sum() > (a0 > 0.5).sum()
    elif position == "center":
        assert red(edge_out) and red(x0)
    else:
        assert a1[row, edge_out - 1].item() < 0.05 and red(edge_in)
        assert (a1 > 0.5).sum() == (a0 > 0.5).sum()


def test_turned_and_stretched_text_is_drawn_too(ctx):
    tall = Canvas(200, 200, dpi=72.0)
    straight = draw(text_layer(text="HH"), canvas=tall, ctx=ctx)[..., 3]
    x0, y0, x1, y1 = ink_box(straight)
    turned = draw(text_layer(text="HH", transform=Transform(rotation=math.pi / 2)), canvas=tall, ctx=ctx)[..., 3]
    tx0, ty0, tx1, ty1 = ink_box(turned)
    assert abs((tx1 - tx0) - (y1 - y0)) <= 1 and abs((ty1 - ty0) - (x1 - x0)) <= 1
    assert turned.sum().item() == pytest.approx(straight.sum().item(), rel=0.03)
    wide = draw(text_layer(text="HH", hscale=1.5, transform=Transform(tx=-0.8)), canvas=tall, ctx=ctx)[..., 3]
    wx0, _, wx1, _ = ink_box(wide)
    assert (wx1 - wx0) == pytest.approx(1.5 * (x1 - x0), abs=2)


def test_a_missing_font_still_draws(ctx):
    alpha = draw(text_layer(font="No Such Font"), ctx=ctx)[..., 3]
    assert alpha.max() > 0.9


def test_type_size_is_in_points_at_the_canvas_dpi(ctx):
    at72 = ink_box(draw(text_layer(text="H"), ctx=ctx)[..., 3])
    at144 = ink_box(draw(text_layer(text="H", size=30.0), canvas=Canvas(200, 100, dpi=144.0), ctx=ctx)[..., 3])
    assert (at72[3] - at72[1]) == pytest.approx(at144[3] - at144[1], abs=1)


# ------------------------------------------------------------------ the document


def test_text_layers_save_and_load():
    doc = Document(canvas=CANVAS, layers=[text_layer(text="a\nb", box=[120.0, 80.0], leading=70.0, caps=True, stroke_width=2.0)])
    again = doc_from_json(doc_to_json(doc))
    assert again == doc
    assert json.loads(doc_to_json(doc))["schema"] == 9


def test_older_documents_still_load():
    doc = Document(canvas=CANVAS, layers=[])
    data = json.loads(doc_to_json(doc))
    data["schema"] = 6
    assert doc_from_json(json.dumps(data)) == doc


@pytest.mark.parametrize(
    "bad",
    [{"size": 0.0}, {"align": "middle"}, {"stroke_position": "around"}, {"box": [10.0]}, {"box": [0.0, 5.0]}, {"color": "red"}, {"hscale": 0.0}, {"leading": -1.0}, {"font": ""}],
)
def test_bad_type_settings_are_refused(bad):
    with pytest.raises(DocumentError):
        validate(Document(canvas=CANVAS, layers=[text_layer(**bad)]))


# ------------------------------------------------------------------ commands


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 200, "height_px": 100, "dpi": 72.0}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [8], "z_dim": 2}})
    s.new_history()
    return s


def test_add_text_makes_a_layer_named_after_its_text(session):
    bottom = session.doc.layers[0].id
    made = session.apply({"op": "add_text", "props": {"text": "Hello world\nsecond", "size": 30}, "transform": {"tx": 0.5, "ty": -0.2}, "above": bottom})
    layer = session.doc.layers[1]
    assert isinstance(layer, TextLayer) and layer.id == made
    assert layer.name == "Hello world" and layer.size == 30.0
    assert (layer.transform.tx, layer.transform.ty) == (0.5, -0.2)


def test_typing_in_one_gesture_is_one_undo_step(session):
    made = session.apply({"op": "add_text", "props": {"text": ""}}, gesture="g1")
    for text in ("H", "Hi", "Hi!"):
        session.apply({"op": "set_text", "id": made, "props": {"text": text}}, gesture="g1")
    assert session.doc.layers[-1].text == "Hi!"
    session.undo()
    assert all(l.id != made for l in session.doc.layers)
    session.redo()
    session.apply({"op": "set_text", "id": made, "props": {"size": 20, "font": "Times New Roman", "align": "right"}}, gesture="g2")
    session.undo()
    assert session.doc.layers[-1].size == 48.0 and session.doc.layers[-1].text == "Hi!"


def test_a_renamed_text_layer_keeps_its_name(session):
    made = session.apply({"op": "add_text", "props": {"text": "first"}})
    session.apply({"op": "set_text", "id": made, "props": {"text": "second"}})
    assert session.doc.layers[-1].name == "second"
    session.apply({"op": "set_layer", "id": made, "props": {"name": "Title"}})
    session.apply({"op": "set_text", "id": made, "props": {"text": "third"}})
    assert session.doc.layers[-1].name == "Title"


def test_text_commands_refuse_what_they_do_not_know(session):
    made = session.apply({"op": "add_text", "props": {"text": "a"}})
    with pytest.raises(CommandError):
        session.apply({"op": "set_text", "id": made, "props": {"colour": "#fff"}})
    with pytest.raises(CommandError):
        session.apply({"op": "set_text", "id": session.doc.layers[0].id, "props": {"text": "x"}})
    with pytest.raises(CommandError):
        session.apply({"op": "set_text", "id": made, "props": {"size": -3}})


def test_names_follow_the_first_line():
    assert text_name("") == "Text" and text_name("\n  \n hi there \nmore") == "hi there"
    assert len(text_name("x" * 100)) == 32


def test_the_render_key_follows_the_type_not_the_name(session):
    made = session.apply({"op": "add_text", "props": {"text": "a"}})
    key = lambda: render_key(session.doc.layers[-1], 0, session.doc.canvas)
    k0 = key()
    session.apply({"op": "set_layer", "id": made, "props": {"name": "n"}})
    assert key() == k0
    session.apply({"op": "set_text", "id": made, "props": {"tracking": 50}})
    assert key() != k0


def test_rasterize_turns_text_into_pixels_that_look_the_same(session):
    made = session.apply({"op": "add_text", "props": {"text": "Hey", "size": 40, "color": "#ff0000"}, "transform": {"rotation": 0.3}})
    before = render_layer(session.doc.layers[-1], session.doc.canvas, canvas_region(session.doc.canvas), session.ctx)
    session.apply({"op": "rasterize_layer", "id": made}, gesture="r")
    after = session.doc.layers[-1]
    assert isinstance(after, ImageLayer) and after.kind == "pixels" and after.id == made
    assert session.ctx.assets.size(after.asset) == (200, 100)
    out = render_layer(after, session.doc.canvas, canvas_region(session.doc.canvas), session.ctx)
    assert (out[..., 3] - before[..., 3]).abs().max() < 0.01
    session.undo()
    assert isinstance(session.doc.layers[-1], TextLayer)


def test_text_saves_and_opens_with_the_project(session, tmp_path):
    session.apply({"op": "add_text", "props": {"text": "kept", "box": [100, 50], "align": "justify"}})
    path = session.save(tmp_path / "p.cppn")
    session.apply({"op": "remove_layer", "id": session.doc.layers[-1].id})
    session.open(path)
    layer = session.doc.layers[-1]
    assert isinstance(layer, TextLayer) and (layer.text, layer.box, layer.align) == ("kept", [100.0, 50.0], "justify")


def test_a_bigger_canvas_keeps_type_its_size_in_pixels(session):
    session.apply({"op": "add_text", "props": {"text": "H", "size": 40}})
    canvas = session.doc.canvas
    h0 = ink_box(render_layer(session.doc.layers[-1], canvas, canvas_region(canvas), session.ctx)[..., 3])
    session.apply({"op": "set_canvas", "props": {"width_px": 400, "height_px": 200}, "layers": "keep"})
    canvas = session.doc.canvas
    h1 = ink_box(render_layer(session.doc.layers[-1], canvas, canvas_region(canvas), session.ctx)[..., 3])
    assert (h1[3] - h1[1]) == pytest.approx(h0[3] - h0[1], abs=1)


# ------------------------------------------------------------------ served to the UI


def test_fonts_are_served_for_the_ui(device, tmp_path, index):
    from fastapi.testclient import TestClient

    from cppn_studio.app.server import create_app

    app = create_app(Session(device, tmp_path / "work", tmp_path / "home", seed=1), None, mads_per_sec=1e15)
    with TestClient(app, base_url="http://127.0.0.1", headers={"host": "127.0.0.1"}) as client:
        listed = client.get("/api/fonts").json()
        bold = next(f for f in listed if (f["family"], f["style"]) == ("Arial", "Bold"))
        assert set(bold) == {"id", "family", "style", "weight", "italic"}
        metrics = client.get(f"/api/fonts/{bold['id']}/metrics").json()
        assert metrics["upm"] == 2048 and metrics["kern"]
        file = client.get(f"/api/fonts/{bold['id']}/file")
        assert file.status_code == 200 and file.content == (index.by_id(bold["id"]) and Path(index.by_id(bold["id"]).path).read_bytes())
        assert client.get("/api/fonts/nope/file").status_code == 404


# ------------------------------------------------------------------ for agents


def test_an_agent_can_find_fonts_and_make_text(device, tmp_path):
    from cppn_studio.mcp.studio import Studio

    studio = Studio(device, tmp_path / "work", seed=4)
    studio.call("new_project", {"width": 200, "height": 100})
    listed = "\n".join(c["text"] for c in studio.call("list_fonts", {"query": "aria"}))
    assert "Arial: Regular, Bold, Italic" in listed and "Times" not in listed
    studio.call("apply", {"commands": [{"op": "add_text", "props": {"text": "Title", "font": "Arial", "style": "Bold"}}]})
    summary = "\n".join(c["text"] for c in studio.call("get_document", {}))
    assert "text 'Title' in Arial Bold 48pt" in summary


# ------------------------------------------------------------------ the same layout in the UI

CASES = json.loads((Path(__file__).parent / "fixtures" / "text_layout_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda c: c["text"][:20] or "empty")
def test_layout_matches_the_cases_the_ui_is_held_to(case):
    """tests/fixtures/text_layout_cases.json holds the UI's layout (frontend/src/text/layout.ts) to
    the same answers, so its preview puts every glyph where the engine draws it."""
    from dataclasses import asdict

    lay = layout(case["text"], CASES["metrics"], CASES["dpi"], **case["opts"])
    got = {"glyphs": [asdict(g) for g in lay.glyphs], "lines": [asdict(l) for l in lay.lines], "size": lay.size, "ascent": lay.ascent, "descent": lay.descent, "bounds": list(lay.bounds), "overflow": lay.overflow, "fit": lay.fit}
    if "rules" in case["expected"]:
        got["rules"] = [list(r) for r in lay.rules]
    assert json.dumps(got, sort_keys=True) == json.dumps(case["expected"], sort_keys=True)


def test_a_stroke_wider_than_the_letters_is_solid_not_a_ring(ctx):
    # FreeType's stroker turns a band much wider than the glyph inside out: a ring far from the letters
    layer = text_layer(text="Hi", size=30.0, stroke_width=200.0, stroke_position="outside", stroke_color="#ff0000")
    alpha = draw(layer, ctx=ctx)[..., 3]
    assert alpha.min().item() > 0.99


@pytest.mark.parametrize("props", [{"size": 10000.0, "hscale": 1.5}, {"size": 10000.0, "vscale": 0.8}, {"size": 3000.0, "hscale": 10.0, "vscale": 10.0}, {"size": 10000.0, "hscale": 10.0, "vscale": 10.0}, {"size": 10000.0}])
def test_huge_text_renders_without_failing(ctx, props):
    layer = text_layer(text="Hi", **props)
    out = draw(layer, ctx=ctx)
    assert out.shape == (100, 200, 4) and torch.isfinite(out).all()


def test_huge_straight_text_still_covers_where_its_letters_are(ctx):
    # an "H" 10000 pt tall centred on the canvas: the canvas sits inside one of its strokes or its gap
    small = draw(text_layer(text="I", size=1000.0), canvas=Canvas(200, 100, dpi=72.0), ctx=ctx)[..., 3]
    big = draw(text_layer(text="I", size=10000.0, align="center"), canvas=Canvas(200, 100, dpi=72.0), ctx=ctx)[..., 3]
    assert small.mean().item() > 0.0 and big.mean().item() > 0.05  # not blank


@pytest.mark.parametrize("props, word", [({"text": 5}, "text"), ({"text": None}, "text"), ({"text": ["a"]}, "text"), ({"box": ["a", "b"]}, "box"), ({"box": 3}, "box")])
def test_wrong_types_are_refused_by_name(session, props, word):
    made = session.apply({"op": "add_text", "props": {"text": "a"}})
    with pytest.raises(CommandError, match=word) as e:
        session.apply({"op": "set_text", "id": made, "props": props})
    assert "bad command" not in str(e.value)


# ------------------------------------------------------------------ forced bold, italic, underline, scripts


def test_faux_styles_default_off_and_save_with_the_layer():
    layer = text_layer()
    assert (layer.bold, layer.italic, layer.underline, layer.script) == (False, False, False, "none")
    mine = text_layer(bold=True, italic=True, underline=True, script="sub")
    doc = Document(canvas=CANVAS, layers=[mine])
    assert doc_from_json(doc_to_json(doc)) == doc


def test_documents_saved_before_faux_styles_open_unchanged():
    data = json.loads(doc_to_json(Document(canvas=CANVAS, layers=[text_layer()])))
    for key in ("bold", "italic", "underline", "script"):
        del data["layers"][0][key]
    layer = doc_from_json(json.dumps(data)).layers[0]
    assert (layer.bold, layer.italic, layer.underline, layer.script) == (False, False, False, "none")


@pytest.mark.parametrize("bad", [{"script": "up"}, {"script": 1}, {"bold": "yes"}, {"italic": 1}, {"underline": None}])
def test_bad_faux_style_values_are_refused(bad):
    with pytest.raises(DocumentError):
        validate(Document(canvas=CANVAS, layers=[text_layer(**bad)]))


def test_set_text_takes_the_faux_styles_and_they_change_the_render_key(session):
    made = session.apply({"op": "add_text", "props": {"text": "a"}})
    before = render_key(session.doc.layers[-1], session.doc)
    session.apply({"op": "set_text", "id": made, "props": {"bold": True, "script": "super"}})
    layer = session.doc.layers[-1]
    assert layer.bold and layer.script == "super"
    assert render_key(layer, session.doc) != before
    with pytest.raises(CommandError):
        session.apply({"op": "set_text", "id": made, "props": {"script": "tiny"}})
    with pytest.raises(CommandError):
        session.apply({"op": "set_text", "id": made, "props": {"bold": "yes"}})


def test_metrics_carry_underline_and_script_values(index):
    m = font_metrics(arial(index))
    assert m["underlineThickness"] > 0 > m["underlinePosition"]
    assert 0 < m["subscriptSize"] < m["upm"] and m["superscriptOffset"] > 0 and m["subscriptOffset"] > 0


def test_scripts_are_smaller_and_shifted(index):
    plain = lay(index, "ab")
    up = lay(index, "ab", script="super")
    down = lay(index, "ab", script="sub")
    assert up.size < plain.size and down.size < plain.size
    assert up.glyphs[1].x < plain.glyphs[1].x  # narrower advances
    assert up.glyphs[0].y < plain.glyphs[0].y < down.glyphs[0].y  # y is down
    assert plain.glyphs[0].y == 0


def test_underline_is_a_rule_under_each_line_from_its_first_to_its_last_letter(index):
    out = lay(index, "ab \ncd", underline=True)
    assert len(out.rules) == 2
    first = out.rules[0]
    assert first[0] == pytest.approx(out.lines[0].x) and first[1] == pytest.approx(out.lines[0].x + out.lines[0].width)
    assert first[2] < first[3] and first[2] > out.lines[0].y  # below the baseline
    assert lay(index, "ab").rules == []


def test_faux_bold_thickens_the_letters_and_keeps_their_places(ctx):
    plain = draw(text_layer(text="l"), ctx=ctx)[..., 3]
    bold = draw(text_layer(text="l", bold=True), ctx=ctx)[..., 3]
    assert bold.sum() > plain.sum() * 1.15
    x0, _, x1, _ = ink_box(plain)
    bx0, _, bx1, _ = ink_box(bold)
    assert bx0 <= x0 and bx1 >= x1 and (bx0 + bx1) / 2 == pytest.approx((x0 + x1) / 2, abs=1.1)


def test_faux_italic_leans_the_letters_right(ctx):
    def lean(alpha):
        h = alpha.shape[0]
        ys, xs = torch.nonzero(alpha > 0.5, as_tuple=True)
        top, bottom = ys < (ys.min() + ys.max()) / 2, ys >= (ys.min() + ys.max()) / 2
        return xs[top].float().mean().item() - xs[bottom].float().mean().item()

    plain = draw(text_layer(text="l"), ctx=ctx)[..., 3]
    slanted = draw(text_layer(text="l", italic=True), ctx=ctx)[..., 3]
    assert abs(lean(plain)) < 0.5 and lean(slanted) > 3.0
    # tan(12 degrees) of the height between the two halves' centres
    assert lean(slanted) == pytest.approx(0.2126 * 0.5 * (ink_box(slanted)[3] - ink_box(slanted)[1]), rel=0.25)


def test_underline_draws_a_line_below_the_baseline(ctx):
    plain = draw(text_layer(text="H"), ctx=ctx)[..., 3]
    under = draw(text_layer(text="H", underline=True), ctx=ctx)[..., 3]
    assert ink_box(under)[3] > ink_box(plain)[3]
    assert under.sum() > plain.sum()
    row = ink_box(under)[3] - 1
    assert (under[row] > 0.5).sum() >= (ink_box(plain)[2] - ink_box(plain)[0]) * 0.9  # spans the letter


def test_super_and_subscript_draw_smaller_and_off_the_line(ctx):
    plain = ink_box(draw(text_layer(text="x"), ctx=ctx)[..., 3])
    up = ink_box(draw(text_layer(text="x", script="super"), ctx=ctx)[..., 3])
    down = ink_box(draw(text_layer(text="x", script="sub"), ctx=ctx)[..., 3])
    assert up[3] - up[1] < plain[3] - plain[1] and up[3] < plain[3] < down[3]


@pytest.mark.parametrize("position", ["outside", "center", "inside"])
def test_faux_styles_take_a_stroke_and_a_turn_too(ctx, position):
    layer = text_layer(text="Hi", bold=True, italic=True, underline=True, stroke_width=3.0, stroke_position=position, stroke_color="#ff0000", transform=Transform(rotation=0.2, scale=0.8))
    out = draw(layer, ctx=ctx)
    assert out[..., 3].sum() > 0 and torch.isfinite(out).all()
    straight = draw(text_layer(text="Hi", bold=True, italic=True, underline=True, stroke_width=3.0, stroke_position=position, stroke_color="#ff0000"), ctx=ctx)
    assert (straight[..., 0] > 0.9).any() and (straight[..., 2] < 0.1).any()  # red stroke appears


SETTINGS = {"text": "Kept", "size": 40, "leading": 50, "tracking": 30, "kerning": False, "hscale": 1.5, "vscale": 0.8,
            "baseline": 4, "caps": True, "bold": True, "stroke_width": 2, "stroke_position": "inside"}


def _text_state(layer):
    return {k: getattr(layer, k) for k in SETTINGS} | {"transform": dataclasses.asdict(layer.transform)}


def _stretched(session):
    made = session.apply({"op": "add_text", "props": SETTINGS})
    session.apply({"op": "set_layer", "id": made, "props": {"transform": {"tx": 0.2, "scale_x": 1.6, "scale_y": 1.2, "rotation": 10}}})
    return made, _text_state(next(l for l in session.doc.layers if l.id == made))


@pytest.mark.parametrize("how", ["duplicate", "copy_paste"])
def test_a_copied_text_layer_keeps_every_type_setting_and_its_transform(session, how):
    made, before = _stretched(session)
    if how == "duplicate":
        session.apply({"op": "duplicate_layer", "id": made})
    else:
        assert session.copy_layers([made]) == 1
        session.apply({"op": "paste_layers", "above": made})
    copy = session.doc.layers[-1]
    assert copy.id != made and _text_state(copy) == before


def test_a_type_setting_and_its_undo_leave_the_transform_alone(session):
    made, before = _stretched(session)
    session.apply({"op": "set_text", "id": made, "props": {"hscale": 2.0}}, gesture="h")
    layer = next(l for l in session.doc.layers if l.id == made)
    assert layer.hscale == 2.0 and dataclasses.asdict(layer.transform) == before["transform"]
    session.undo()
    assert _text_state(next(l for l in session.doc.layers if l.id == made)) == before
    session.redo()
    layer = next(l for l in session.doc.layers if l.id == made)
    assert layer.hscale == 2.0 and dataclasses.asdict(layer.transform) == before["transform"]


def test_a_glyph_enlarged_at_a_fractional_place_is_drawn_not_refused():
    # "box offset can't be negative": a glyph drawn larger (a closer render, as scattered training
    # points read their target from) whose corner falls between pixels
    import numpy as np
    from cppn_studio.text.render import _stamp_scaled

    glyph = np.ones((4, 4), dtype=np.float32)
    for gx, gy, k in [(3.4, 2.7, 2.5), (-1.3, 0.6, 3.0), (5.9, 5.9, 1.7), (2.2, 2.2, 0.6)]:
        acc = np.zeros((20, 20), dtype=np.float32)
        _stamp_scaled(acc, glyph, gx, gy, k)
        x1, y1 = min(20.0, gx + 4 * k), min(20.0, gy + 4 * k)
        area = (x1 - max(0.0, gx)) * (y1 - max(0.0, gy))  # the part of the enlarged glyph on `acc`
        assert abs(float(acc.sum()) - area) < 0.25 * area + 2, (gx, gy, k, float(acc.sum()), area)
