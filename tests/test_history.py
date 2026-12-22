"""The History panel's side of the engine: the list of steps, jumping to one, and their pictures."""

import io
import json
import time

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from cppn_studio.app import session as session_module
from cppn_studio.app.history import StepPictures, _Images
from cppn_studio.app.server import create_app
from cppn_studio.app.session import CommandError, Session
from cppn_studio.app.worker import BACKGROUND, Worker
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.serialize import doc_to_json
from cppn_studio.net.coords import canvas_region


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [8, 8], "z_dim": 4}})
    s.new_history()
    return s


def _stroke(s, layer, y, **more):
    s.apply({"op": "paint", "id": layer, "on": "layer", "points": [[-0.8, y], [0.8, y]], "size": 0.3, "colour": "#ff0000", **more})


def _edits(s):
    """A bit of everything: weights, pixels, copies, deletions, the selection."""
    a = s.doc.layers[0].id
    s.apply({"op": "reseed", "id": a, "seed": 11})
    s.apply({"op": "set_z", "id": a, "z": [1.0, -1.0, 0.5, 0.2]})
    s.apply({"op": "add_pixels", "id": "px"})
    _stroke(s, "px", 0.4)
    _stroke(s, "px", -0.4)
    s.apply({"op": "duplicate_layers", "copies": [{"id": a, "copy": "a2"}]})
    s.apply({"op": "scale_weights", "id": "a2", "column": 1, "factor": 2.0})
    s.apply({"op": "set_selection", "selection": {"shape": "rect", "box": [-0.5, -0.5, 0.5, 0.5]}, "label": "New selection"})
    s.apply({"op": "set_net", "id": a, "props": {"widths": [6]}})
    s.apply({"op": "remove_layer", "id": "a2"})


def _state(s):
    weights = {l.id: {k: v.cpu().clone() for k, v in s.ctx.nets.get(l).state_dict().items()} for l in s.doc.layers if l.kind == "cppn"}
    return doc_to_json(s.doc), weights


def _same(a, b):
    assert a[0] == b[0] and a[1].keys() == b[1].keys()
    for i in a[1]:
        assert a[1][i].keys() == b[1][i].keys() and all(torch.equal(a[1][i][k], b[1][i][k]) for k in a[1][i])


# ---------------------------------------------------------------- the list


def test_the_list_names_each_step_and_its_layer(session):
    s = session
    s.apply({"op": "set_layer", "id": s.doc.layers[0].id, "props": {"name": "Sky"}})
    _edits(s)
    rows, at = s.history()
    assert [(r["label"], r["layer"]) for r in rows] == [
        ("New project", None),
        ("Rename layer", "Sky"),
        ("New seed", "Sky"),
        ("Change latent", "Sky"),
        ("Add pixel layer", "Pixels 2"),
        ("Paint", "Pixels 2"),
        ("Paint", "Pixels 2"),
        ("Duplicate layer", "Sky"),
        ("Scale weights", "Sky copy"),
        ("New selection", None),
        ("Edit network", "Sky"),
        ("Delete layer", "Sky copy"),
    ]
    assert rows[5]["op"] == "paint" and rows[5]["on"] == "px" and at == rows[-1]["id"]
    assert len({r["id"] for r in rows}) == len(rows)
    s.undo()
    assert s.history() == (rows, rows[-2]["id"])  # an undone step stays, and keeps its id


def test_a_gesture_is_one_row_and_several_layers_are_counted(session):
    s = session
    ids = [s.doc.layers[0].id, s.apply({"op": "add_cppn", "id": "b"})]
    s.new_history()
    for v in (0.9, 0.5):
        for i in ids:
            s.apply({"op": "set_layer", "id": i, "props": {"opacity": v}}, "g")
    rows, _ = s.history()
    assert [(r["label"], r["layer"]) for r in rows[1:]] == [("Change opacity", "2 layers")]


def test_new_and_open_empty_the_list(session, tmp_path):
    _edits(session)
    session.save(tmp_path / "a.cppn")
    session.open(tmp_path / "a.cppn")
    rows, at = session.history()
    assert [(r["label"], r["op"]) for r in rows] == [("Open a.cppn", "open")] and at == rows[0]["id"]
    session.apply({"op": "reseed", "id": session.doc.layers[0].id, "seed": 5})
    session.new(100, 100, 72)
    assert [r["label"] for r in session.history()[0]] == ["New project"]


def test_the_oldest_steps_go_and_the_last_to_go_is_where_the_list_begins(session, monkeypatch):
    monkeypatch.setattr(session_module, "UNDO_DEPTH", 3)
    a = session.doc.layers[0].id
    for v in range(1, 6):
        session.apply({"op": "set_layer", "id": a, "props": {"opacity": v / 10}})
    rows, _ = session.history()
    assert len(rows) == 4 and rows[0]["label"] == "Change opacity"
    assert session.jump(rows[0]["id"]) and session.doc.layers[0].opacity == 0.2
    session.jump(rows[-1]["id"])
    with pytest.raises(CommandError):  # a batch that fails puts the list back, where it begins too
        session.apply_all([{"op": "set_layer", "id": a, "props": {"opacity": 0.9}}, {"op": "nonsense"}])
    assert session.history() == (rows, rows[-1]["id"])


# ---------------------------------------------------------------- jumping


def test_a_jump_ends_where_undoing_and_redoing_that_many_times_does(session):
    s = session
    states = [_state(s)]
    a = s.doc.layers[0].id
    apply = s.apply

    def noted(cmd, gesture=None):
        made = apply(cmd, gesture)
        states.append(_state(s))
        return made

    s.apply = noted
    _edits(s)
    ids = [r["id"] for r in s.history()[0]]
    assert len(ids) == len(states)
    for to in (3, 7, 0, 10, 5, 1, 9, len(ids) - 1, 0):
        assert s.jump(ids[to])
        _same(_state(s), states[to])
        assert s.history()[1] == ids[to] and (len(s._undo), len(s._redo)) == (to, len(ids) - 1 - to)
    assert a == s.doc.layers[0].id


def test_a_jump_to_where_it_is_or_to_a_step_that_is_gone_does_nothing(session):
    s = session
    _edits(s)
    rows, at = s.history()
    s.dirty = False
    assert not s.jump(at) and not s.jump(10**9) and not s.dirty
    s.jump(rows[4]["id"])
    s.apply({"op": "set_layer", "id": "px", "props": {"opacity": 0.5}})  # takes the undone steps away
    before = _state(s)
    assert not s.jump(rows[6]["id"])
    _same(_state(s), before)


def _trainable(s):
    a = s.doc.layers[0].id
    asset = s.import_asset(_png(), "t.png")["id"]
    s.apply({"op": "set_train", "id": a, "props": {"objectives": [{"id": "o", "kind": "image", "asset": asset}], "resolution": 64}})
    return a


def _png():
    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(0).random((20, 30, 3)) * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_a_jump_during_a_run_ends_it_as_one_step(session):
    s = session
    a = _trainable(s)
    s.new_history()
    s.apply({"op": "set_layer", "id": a, "props": {"opacity": 0.5}})
    before, base = _state(s), s.history()[0][0]["id"]
    s.train_start(a)
    s.train_run(60, until_step=3)
    s.apply({"op": "set_layer", "id": a, "props": {"name": "Trained"}})
    after = s.history()[1]
    s.train_run(60, until_step=5)
    assert s.jump(base) and (s.trainer is None or s.trainer.status == "stopped")
    rows, at = s.history()
    assert [r["label"] for r in rows] == ["New project", "Change opacity", "Train layer", "Rename layer"] and at == base
    assert rows[2]["layer"] == "Layer 1" and rows[2]["op"] == "train"
    s.jump(rows[1]["id"])
    _same(_state(s), before)
    s.jump(after)
    assert s.doc.layers[0].trained_steps == 5


def test_a_jump_to_an_undone_step_during_a_run_leaves_both_alone(session):
    s = session
    a = _trainable(s)
    for v in (0.9, 0.8):
        s.apply({"op": "set_layer", "id": a, "props": {"opacity": v}})
    s.undo()
    rows, at = s.history()
    s.train_start(a)
    s.train_run(60, until_step=2)
    assert not s.jump(rows[-1]["id"])  # ending the run would delete it
    assert s.trainer.status == "running" and s.history() == (rows, at)
    s.train_stop()


# ---------------------------------------------------------------- pictures


def _drawn(pictures, step_id):
    return np.asarray(Image.open(io.BytesIO(pictures.kept[step_id][1])).convert("RGBA"), dtype=float)


def _reference(s):
    with torch.no_grad():
        return composite_region(s.doc, canvas_region(s.doc.canvas, 108, 72), s.ctx).cpu().numpy() * 255


def test_every_step_gets_a_picture_of_the_document_as_it_was(session):
    s = session
    _edits(s)
    s.jump(s.history()[0][6]["id"])  # some undone, some not
    was = _state(s)
    pictures = StepPictures(s)
    while pictures.draw_next(lambda: False):
        pass
    _same(_state(s), was)
    rows = s.history()[0]
    assert set(pictures.kept) == {r["id"] for r in rows}
    seen = []
    for r in rows:
        s.jump(r["id"])
        want, got = _reference(s), _drawn(pictures, r["id"])
        assert got.shape == want.shape and np.abs(got - want)[..., :3].mean() < 6, r["label"]
        seen.append(want)
    assert np.abs(seen[1] - seen[0]).mean() > 6 and np.abs(seen[4] - seen[5]).mean() > 3  # or the test shows nothing


def test_the_picture_nearest_the_current_step_comes_first(session):
    _edits(session)
    rows = session.history()[0]
    session.jump(rows[5]["id"])
    pictures, order = StepPictures(session), []
    while pictures.draw_next(lambda: False):
        order += [i for i in pictures.kept if i not in order]
    assert order[0] == rows[5]["id"] and set(order[1:3]) == {rows[4]["id"], rows[6]["id"]}


def test_pictures_go_with_their_steps_and_are_drawn_again_when_a_step_changes(session):
    s, pictures = session, StepPictures(session)
    a = s.doc.layers[0].id
    draw = lambda: [None for _ in iter(lambda: pictures.draw_next(lambda: False), False)]  # noqa: E731
    s.apply({"op": "set_layer", "id": a, "props": {"opacity": 0.9}}, "g")
    draw()
    step = s.history()[1]
    first = pictures.kept[step]
    s.apply({"op": "set_layer", "id": a, "props": {"opacity": 0.1}}, "g")  # the same drag goes on
    draw()
    assert s.history()[1] == step and pictures.kept[step] != first
    s.undo()
    draw()
    assert step in pictures.kept  # it can be redone
    s.apply({"op": "set_layer", "id": a, "props": {"opacity": 0.3}})
    draw()
    assert step not in pictures.kept and len(pictures.kept) == 2
    s.new(100, 200, 72)
    draw()
    assert list(pictures.kept) == [s.history()[1]] and _drawn(pictures, s.history()[1]).shape == (72, 36, 4)


def test_drawing_gives_way_and_leaves_nothing_behind(session):
    _edits(session)
    was = _state(session)
    pictures = StepPictures(session)
    for looks in range(0, 12, 3):  # something comes up at one look or another
        left = iter([False] * looks)
        assert pictures.draw_next(lambda: next(left, True))
    _same(_state(session), was)


def test_coarse_images_are_the_stores_own(device, tmp_path):
    from cppn_studio.assets.store import AssetStore

    rng = np.random.default_rng(1)
    a = (rng.random((331, 257, 4)) * 255).astype(np.uint8)
    b = a.copy()
    b[140:150, 20:60] = 7
    store = AssetStore(tmp_path / "s")
    ids = [store.add_array(a), store.add_array(b)]
    store.flush()
    images = _Images(store)
    for i in ids:
        for level in range(5):
            small = images.image(i, level)
            assert np.array_equal(small, AssetStore(store.root).image(i, level)), level
    assert {k[1] for k in store._images} == {0}  # none left in the store


# ---------------------------------------------------------------- the window's messages


@pytest.fixture
def served(session):
    app = create_app(session, None, picker=lambda *a: None, mads_per_sec=1e15)
    with TestClient(app, base_url="http://127.0.0.1", headers={"host": "127.0.0.1"}) as client:
        yield client, app


def _until(ws, wanted):
    while True:
        msg = ws.receive()
        if msg.get("text") is not None and (got := json.loads(msg["text"]))["type"] == wanted:
            return got


def test_a_state_says_only_what_changed_in_the_history(served, session):
    client, _ = served
    a = session.doc.layers[0].id
    with client.websocket_connect("/ws") as ws:

        def send(**msg):
            ws.send_json(msg)
            return _until(ws, "state").get("history")

        first = send(type="hello")
        assert first["keep"] == 0 and [r["label"] for r in first["steps"]] == ["New project"]
        rows = first["steps"]
        for n in range(3):
            got = send(type="cmd", seq=n, cmd={"op": "reseed", "id": a, "seed": n})
            assert got["keep"] == n + 1 and len(got["steps"]) == 1 and got["first"] == rows[0]["id"]
            rows += got["steps"]
        assert send(type="cmd", seq=3, cmd={"op": "nonsense"}) is None
        assert send(type="undo") == {"first": rows[0]["id"], "keep": 4, "steps": [], "at": rows[2]["id"]}
        assert send(type="jump", step=rows[0]["id"])["at"] == rows[0]["id"]
        assert send(type="jump", step=rows[3]["id"])["at"] == rows[3]["id"]
        assert send(type="jump", step=10**9) is None


def test_the_history_sent_drops_the_steps_that_went(served, session, monkeypatch):
    monkeypatch.setattr(session_module, "UNDO_DEPTH", 2)
    client, _ = served
    a = session.doc.layers[0].id
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        rows = _until(ws, "state")["history"]["steps"]
        for n in range(5):
            ws.send_json({"type": "cmd", "seq": n, "cmd": {"op": "reseed", "id": a, "seed": n}})
            got = _until(ws, "state")["history"]
            start = next(i for i, r in enumerate(rows) if r["id"] == got["first"])
            rows = rows[start : start + got["keep"]] + got["steps"]
            assert rows == session.history()[0] and len(got["steps"]) == 1


def test_pictures_are_drawn_only_while_a_window_wants_them(served, session):
    client, app = served
    a, pictures = session.doc.layers[0].id, app.state.engine.pictures
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "reseed", "id": a, "seed": 1}})
        _until(ws, "state")
        time.sleep(0.6)
        assert not pictures.kept
        ws.send_json({"type": "step_pictures", "on": True})
        got = {}
        while len(got) < 2:
            got |= _until(ws, "step_pictures")["pictures"]
        assert set(got) == {str(r["id"]) for r in session.history()[0]} and all(v.startswith("data:image/webp;base64,") for v in got.values())
        ws.send_json({"type": "step_pictures", "on": False})
        ws.send_json({"type": "cmd", "seq": 2, "cmd": {"op": "reseed", "id": a, "seed": 2}})
        _until(ws, "state")
        time.sleep(0.6)
        assert len(pictures.kept) == 2


def test_no_picture_is_drawn_while_a_run_goes_on(served, session):
    _, app = served
    a, engine = _trainable(session), app.state.engine

    class Window:
        wants_pictures, closed, pictured = True, False, {}
        send = staticmethod(lambda payload: None)

    window = Window()
    engine.connections.add(window)
    try:
        app.state.worker.submit(lambda: session.train_start(a)).result(20)
        assert app.state.worker.submit(engine.draw_step_picture).result(20) is False and not engine.pictures.kept
        app.state.worker.submit(session.train_stop).result(20)
        app.state.worker.submit(engine.draw_step_picture).result(20)
        assert engine.pictures.kept
    finally:
        engine.connections.discard(window)


# ---------------------------------------------------------------- spare work


def test_spare_work_waits_for_a_quiet_moment_and_stops_when_there_is_none_left():
    worker, done = Worker(), []
    worker.spare = lambda: done.append(time.monotonic()) or len(done) % 3 != 0
    time.sleep(0.4)
    assert not done  # nothing asked of the engine yet
    for _ in range(5):
        worker.submit(lambda: None, priority=BACKGROUND).result(5)
        time.sleep(0.05)
    last = time.monotonic()
    assert not done
    time.sleep(0.7)
    assert len(done) == 3 and done[0] >= last  # three pieces, then none until there has been a job again
    worker.submit(lambda: None).result(5)
    time.sleep(0.5)
    assert len(done) == 6
    worker.stop()


def test_failing_spare_work_does_not_stop_the_engine():
    worker = Worker()
    worker.spare = lambda: 1 / 0
    worker.submit(lambda: None).result(5)
    time.sleep(0.4)
    assert worker.submit(lambda: 7).result(5) == 7
    worker.stop()
