import io
import json
import threading
import time

import numpy as np
import cppn_studio
import pytest
import tifffile
from fastapi.testclient import TestClient
from PIL import Image

import cppn_studio.app.server as server_module
from cppn_studio import __version__
from cppn_studio.app.server import create_app, decode_frame, encode_frame
from cppn_studio.app.session import Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.net.coords import Region, canvas_region
from cppn_studio.render.layer import RenderCancelled, render_layer

REGION = {"x0": -1.5, "y0": -1.0, "x1": 1.5, "y1": 1.0, "width": 60, "height": 40}


def _session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [32, 16, 8], "z_dim": 4}})
    s.new_history()
    return s


def _client(app):
    """A client addressed to this computer, as the UI is (the engine refuses anything else)."""
    return TestClient(app, base_url="http://127.0.0.1", headers={"host": "127.0.0.1"})


@pytest.fixture
def served(device, tmp_path):
    session = _session(device, tmp_path)
    app = create_app(session, None, picker=lambda purpose, hint=None, folder=None: str(tmp_path / f"picked-{purpose}"), mads_per_sec=1e15)
    with _client(app) as client:
        yield client, session, app


def recv(ws):
    """Next message as ("json", obj) or ("frame", header, pixels)."""
    msg = ws.receive()
    if msg.get("text") is not None:
        return ("json", json.loads(msg["text"]))
    return ("frame", *decode_frame(msg["bytes"]))


def recv_json(ws, wanted):
    while True:
        msg = recv(ws)
        if msg[0] == "json" and msg[1]["type"] == wanted:
            return msg[1]


def test_frame_codec_round_trip():
    header, pixels = decode_frame(encode_frame({"kind": "layer", "req": 3}, b"\x01\x02\x03\x04"))
    assert header == {"kind": "layer", "req": 3} and pixels == b"\x01\x02\x03\x04"


def test_hello_returns_state(served):
    client, session, _ = served
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        state = recv_json(ws, "state")
        assert state["doc"]["layers"][0]["id"] == session.doc.layers[0].id
        assert set(state) >= {"doc", "renderKeys", "maskKeys", "undo", "project"}


def test_command_is_acknowledged_and_undoable(served):
    client, session, _ = served
    layer_id = session.doc.layers[0].id
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 7, "cmd": {"op": "set_layer", "id": layer_id, "props": {"opacity": 0.4}}})
        state = recv_json(ws, "state")
        assert state["ack"] == 7 and state["doc"]["layers"][0]["opacity"] == 0.4 and state["undo"]["canUndo"]
        ws.send_json({"type": "undo"})
        assert recv_json(ws, "state")["doc"]["layers"][0]["opacity"] == 1.0
        ws.send_json({"type": "redo"})
        assert recv_json(ws, "state")["doc"]["layers"][0]["opacity"] == 0.4
        ws.send_json({"type": "cmd", "seq": 8, "cmd": {"op": "add_cppn", "seed": 3, "preset": "tiny"}})
        state = recv_json(ws, "state")
        assert state["created"] == state["doc"]["layers"][1]["id"]


def test_invalid_command_reports_an_error_and_the_unchanged_state(served):
    client, session, _ = served
    before = session.state()
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "set_net", "id": session.doc.layers[0].id, "props": {"widths": []}}})
        error = recv_json(ws, "error")
        assert error["ack"] == 1 and "widths" in error["message"]
        state = recv_json(ws, "state")
        assert state["ack"] == 1 and state["doc"] == before["doc"]
        ws.send_json({"type": "nonsense"})
        assert "nonsense" in recv_json(ws, "error")["message"]


def test_render_returns_the_layer_pixels(served):
    client, session, _ = served
    layer = session.doc.layers[0]
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "render", "layer": layer.id, "kind": "layer", "region": REGION, "req": 1})
        kind, header, pixels = recv(ws)
    assert kind == "frame" and header["final"] and header["req"] == 1 and header["kind"] == "layer"
    assert (header["width"], header["height"]) == (60, 40) and header["region"] == REGION
    assert header["key"] == session.state()["renderKeys"][layer.id]
    assert header["channels"] == 3  # opaque: sent without its alpha
    got = np.frombuffer(pixels, np.uint8).reshape(40, 60, 3)
    want = render_layer(layer, session.doc.canvas, Region(**REGION), session.ctx).cpu().numpy()[..., :3] * 255
    assert np.abs(got.astype(np.float64) - want).max() <= 1.0


def test_slow_networks_get_a_quick_small_pass_first(device, tmp_path):
    session = _session(device, tmp_path)
    app = create_app(session, None, mads_per_sec=1.0)  # pretend the GPU is extremely slow
    with _client(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "render", "layer": session.doc.layers[0].id, "kind": "layer", "region": REGION, "req": 1})
        _, first, _ = recv(ws)
        _, second, pixels = recv(ws)
    assert not first["final"] and (first["width"], first["height"]) == (8, 5)
    assert second["final"] and (second["width"], second["height"]) == (60, 40) and len(pixels) == 60 * 40 * 3


def test_every_layer_gets_its_quick_pass_before_any_is_drawn_in_full(device, tmp_path):
    session = _session(device, tmp_path)
    second = session.apply({"op": "add_cppn"})
    first = session.doc.layers[0].id
    # slow enough that each layer is drawn in two passes
    app = create_app(session, None, picker=lambda purpose, hint=None, folder=None: "picked", mads_per_sec=1.0)
    gate = threading.Event()
    with _client(app) as client, client.websocket_connect("/ws") as ws:
        app.state.worker.submit(gate.wait)  # hold the worker so both requests are queued
        ws.send_json({"type": "render", "layer": first, "kind": "layer", "region": REGION, "req": 1})
        ws.send_json({"type": "render", "layer": second, "kind": "layer", "region": REGION, "req": 2})
        ws.send_json({"type": "pick", "purpose": "open", "req": 1})  # answered off the worker
        recv_json(ws, "picked")  # both requests have been read
        gate.set()
        frames = [recv(ws)[1] for _ in range(4)]
    assert [(f["layer"], f["final"]) for f in frames] == [(first, False), (second, False), (first, True), (second, True)]
    assert app.state.engine.last_render_ms > 0


def test_a_newer_render_request_supersedes_an_older_one(served):
    client, session, app = served
    gate = threading.Event()
    app.state.worker.submit(gate.wait)  # hold the worker so both requests are queued
    layer_id = session.doc.layers[0].id
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "render", "layer": layer_id, "kind": "layer", "region": REGION, "req": 1})
        ws.send_json({"type": "render", "layer": layer_id, "kind": "layer", "region": REGION, "req": 2})
        ws.send_json({"type": "pick", "purpose": "open", "req": 1})  # answered off the worker
        recv_json(ws, "picked")  # both render messages have been received by now
        gate.set()
        _, header, _ = recv(ws)
        assert header["req"] == 2 and header["final"]
        ws.send_json({"type": "hello"})
        assert recv(ws)[0] == "json"  # nothing for req 1 was queued behind it


def test_two_pictures_of_one_layer_asked_for_by_different_views_are_both_answered(served):
    """The layer list, the Train tab and the Layer tab each ask for a thumbnail of the same layer: none may starve."""
    client, session, app = served
    gate = threading.Event()
    app.state.worker.submit(gate.wait)
    layer_id = session.doc.layers[0].id
    small = {**REGION, "width": 24, "height": 16}
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "render", "layer": layer_id, "kind": "thumb", "region": small, "req": 1, "slot": "list"})
        ws.send_json({"type": "render", "layer": layer_id, "kind": "thumb", "region": REGION, "req": 2, "slot": "before-after"})
        # a mask render of a layer with no mask answers "render_none" from the worker, after both thumbnails
        ws.send_json({"type": "render", "layer": layer_id, "kind": "mask", "region": REGION, "req": 3})
        ws.send_json({"type": "pick", "purpose": "open", "req": 1})
        recv_json(ws, "picked")
        gate.set()
        drawn = []
        while (msg := recv(ws))[0] == "frame" or msg[1].get("type") != "render_none":
            if msg[0] == "frame":
                drawn.append(msg[1]["req"])
    assert sorted(drawn) == [1, 2], "one of the two thumbnails was never drawn"


def _paused_render(monkeypatch, session, until):
    """Make the first render pause after its first pass, polling should_cancel until `until()` is true."""
    real = server_module.render_progressive
    calls = {"n": 0, "cancelled": []}

    def slow(layer, canvas, region, ctx, pixels_per_sec, should_cancel=None):
        calls["n"] += 1
        first = calls["n"] == 1
        passes = real(layer, canvas, region, ctx, 1.0, should_cancel)
        yield next(passes)
        if first:
            deadline = time.time() + 20
            while not until() and time.time() < deadline:
                if should_cancel():
                    calls["cancelled"].append(True)
                    raise RenderCancelled()
                time.sleep(0.005)
        yield from passes

    monkeypatch.setattr(server_module, "render_progressive", slow)
    return calls


def _until_final(ws):
    seen = []
    while True:
        msg = recv(ws)
        seen.append(msg[1] if msg[0] == "json" else ("final" if msg[1]["final"] else "partial", msg[1]))
        if msg[0] == "frame" and msg[1]["final"]:
            return seen


def test_an_edit_that_leaves_the_picture_alone_runs_mid_render_without_restarting_it(served, monkeypatch):
    client, session, _ = served
    layer_id = session.doc.layers[0].id
    calls = _paused_render(monkeypatch, session, lambda: session.doc.layers[0].opacity == 0.5)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "render", "layer": layer_id, "kind": "layer", "region": REGION, "req": 1})
        _, header, _ = recv(ws)
        assert not header["final"]
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "set_layer", "id": layer_id, "props": {"opacity": 0.5}}})
        seen = _until_final(ws)
    assert isinstance(seen[0], dict) and seen[0]["type"] == "state" and seen[0]["doc"]["layers"][0]["opacity"] == 0.5
    assert calls == {"n": 1, "cancelled": []}


def test_an_edit_that_changes_the_picture_restarts_its_render_with_the_new_state(served, monkeypatch):
    client, session, _ = served
    layer_id = session.doc.layers[0].id
    calls = _paused_render(monkeypatch, session, lambda: False)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "render", "layer": layer_id, "kind": "layer", "region": REGION, "req": 1})
        recv(ws)
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "set_net", "id": layer_id, "props": {"coord_scale": 3.0}}})
        seen = _until_final(ws)
    state = next(m for m in seen if isinstance(m, dict) and m["type"] == "state")
    # the edit lands either while the full pass is paused (it cancels) or before that pass starts
    # (the waiting pass sees the changed picture and starts again): both restart once, with the new state
    assert calls["n"] == 2 and calls["cancelled"] in ([], [True])
    assert seen[-1][1]["key"] == state["renderKeys"][layer_id]


def test_mask_and_thumb_renders(served, tmp_path):
    client, session, _ = served
    layer_id = session.doc.layers[0].id
    buf = io.BytesIO()
    Image.new("L", (8, 8), 128).save(buf, format="PNG")
    asset = client.post("/api/assets?name=mask.png", content=buf.getvalue()).json()
    assert asset["width"] == 8 and len(asset["id"]) == 16
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "set_mask", "id": layer_id, "mask": {"asset": asset["id"]}}})
        state = recv_json(ws, "state")
        ws.send_json({"type": "render", "layer": layer_id, "kind": "mask", "region": REGION, "req": 5})
        _, header, pixels = recv(ws)
        assert header["kind"] == "mask" and header["key"] == state["maskKeys"][layer_id] and len(pixels) == 60 * 40
        assert abs(pixels[len(pixels) // 2 + 30] - 128) <= 2
        ws.send_json({"type": "render", "layer": layer_id, "kind": "thumb", "region": {**REGION, "width": 24, "height": 16}, "req": 6})
        _, header, pixels = recv(ws)
        assert header["kind"] == "thumb" and header["final"] and len(pixels) == 24 * 16 * 4


def test_upload_then_add_image(served):
    client, session, _ = served
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, format="PNG")
    asset = client.post("/api/assets?name=photo.png", content=buf.getvalue()).json()
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "add_image", "asset": asset["id"]}})
        state = recv_json(ws, "state")
    assert state["doc"]["layers"][1]["kind"] == "image" and state["doc"]["layers"][1]["asset"] == asset["id"]
    bad = client.post("/api/assets?name=notes.png", content=b"not an image")
    assert bad.status_code == 400 and "notes.png" in bad.json()["message"]


def test_variations(served):
    client, session, _ = served
    layer_id = session.doc.layers[0].id
    with client.websocket_connect("/ws") as ws:
        for mode in ("seed", "z"):
            ws.send_json({"type": "variations", "layer": layer_id, "mode": mode, "count": 4, "size": 32, "req": 1})
            info = recv_json(ws, "variations")
            assert info["mode"] == mode and len(info["items"]) == 4
            frames = [recv(ws) for _ in range(4)]
            assert [f[1]["index"] for f in frames] == [0, 1, 2, 3]
            assert all(f[1]["kind"] == "variation" and len(f[2]) == f[1]["width"] * f[1]["height"] * 4 for f in frames)
            assert max(frames[0][1]["width"], frames[0][1]["height"]) == 32
            assert frames[0][2] != frames[1][2]
            if mode == "seed":
                assert len({item["seed"] for item in info["items"]}) == 4
            else:
                assert all(item["seed"] == session.doc.layers[0].net.seed for item in info["items"])
                assert all(len(item["z"]) == 4 for item in info["items"])


def test_files_new_save_open_and_pick(served, tmp_path):
    client, session, _ = served
    target = tmp_path / "p.cppn"
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "pick", "purpose": "save", "req": 7})
        assert recv_json(ws, "picked") == {"type": "picked", "purpose": "save", "req": 7, "path": str(tmp_path / "picked-save")}
        ws.send_json({"type": "save"})
        assert "saved" in recv_json(ws, "error")["message"]
        recv_json(ws, "state")
        ws.send_json({"type": "save", "path": str(target)})
        assert recv_json(ws, "state")["project"] == {"path": str(target), "name": "p.cppn", "dirty": False}
        ws.send_json({"type": "new", "width": 1200, "height": 800, "dpi": 150, "background": None})
        assert recv_json(ws, "state")["doc"]["canvas"]["width_px"] == 1200
        ws.send_json({"type": "open", "path": str(target)})
        assert recv_json(ws, "state")["doc"]["canvas"]["width_px"] == 3000
        ws.send_json({"type": "open", "path": str(tmp_path / "missing.cppn")})
        assert "missing.cppn" in recv_json(ws, "error")["message"]


def test_each_dialog_starts_in_the_folder_last_chosen_for_its_kind(device, tmp_path):
    asked = []

    def picker(purpose, hint=None, folder=None):
        asked.append((purpose, folder))
        return str(tmp_path / ("renders" if purpose == "export" else "work") / f"x-{purpose}")

    app = create_app(_session(device, tmp_path), None, picker=picker, mads_per_sec=1e15)
    with _client(app) as client, client.websocket_connect("/ws") as ws:
        for purpose in ("save", "export", "open", "export"):
            ws.send_json({"type": "pick", "purpose": purpose})
            recv_json(ws, "picked")
    assert asked == [("save", None), ("export", None), ("open", str(tmp_path / "work")), ("export", str(tmp_path / "renders"))]


def test_saved_and_opened_projects_are_offered_again_with_their_pictures(served, tmp_path):
    client, session, _ = served
    a, b = tmp_path / "a.cppn", tmp_path / "b.cppn"
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        assert recv_json(ws, "meta")["recent"] == []
        ws.send_json({"type": "save", "path": str(a)})
        assert [r["path"] for r in recv_json(ws, "meta")["recent"]] == [str(a)]
        ws.send_json({"type": "save", "path": str(b)})
        recv_json(ws, "meta")
        ws.send_json({"type": "open", "path": str(a)})
        recent = recv_json(ws, "meta")["recent"]
    assert [(r["path"], r["name"]) for r in recent] == [(str(a), "a.cppn"), (str(b), "b.cppn")]
    picture = client.get(recent[1]["thumb"])
    assert picture.status_code == 200 and picture.headers["content-type"] == "image/png"
    assert client.get("/api/recent/9/thumb").status_code == 404


def test_a_project_the_app_was_started_with_is_recent_too(device, tmp_path):
    # double-clicking a .cppn file starts the app with it
    session = _session(device, tmp_path)
    session.save(tmp_path / "started.cppn")
    with _client(create_app(session, None, mads_per_sec=1e15)) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        assert [r["name"] for r in recv_json(ws, "meta")["recent"]] == ["started.cppn"]


def test_export_reports_progress_and_writes_the_file(served, tmp_path):
    client, session, _ = served
    out = tmp_path / "out.tif"
    options = {"width": 300, "height": 200, "dpi": 300, "format": "tiff16", "supersample": 1, "alpha": False, "tile": 64}
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "export", "path": str(out), "options": options, "layersDir": str(tmp_path / "layers")})
        progress = []
        while True:
            msg = recv(ws)[1]
            if msg["type"] == "export_progress":
                progress.append((msg["done"], msg["total"]))
            elif msg["type"] == "export_done":
                break
        assert msg["path"] == str(out)
    assert progress[-1][0] == progress[-1][1] and len(progress) >= 20
    assert tifffile.imread(out).shape == (200, 300, 3)
    assert (tmp_path / "layers" / "manifest.json").is_file()


def test_export_errors_and_cancellation(served, tmp_path):
    client, session, app = served
    options = {"width": 300, "height": 200, "dpi": 300, "format": "tiff16", "supersample": 1, "alpha": False, "tile": 64}
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "export", "path": str(tmp_path / "bad.tif"), "options": {**options, "height": 300}})
        assert "aspect" in recv_json(ws, "error")["message"]
        gate = threading.Event()
        app.state.worker.submit(gate.wait)
        ws.send_json({"type": "export", "path": str(tmp_path / "out.tif"), "options": options})
        ws.send_json({"type": "cancel_export"})
        ws.send_json({"type": "hello"})
        gate.set()
        assert recv_json(ws, "export_cancelled")["type"] == "export_cancelled"
    assert not (tmp_path / "out.tif").exists() and not (tmp_path / "bad.tif").exists()


def test_debug_composite_matches_the_engine(served):
    client, session, _ = served
    data = client.get("/api/debug/composite", params=REGION).content
    got = np.frombuffer(data, np.uint8).reshape(40, 60, 4)
    want = composite_region(session.doc, Region(**REGION), session.ctx).cpu().numpy() * 255
    assert np.abs(got.astype(np.float64) - want).max() <= 1.0


def test_status_and_missing_ui(served):
    client, _, _ = served
    status = client.get("/api/status").json()
    assert set(status) >= {"device", "gpuName", "vramUsed", "vramTotal", "lastRenderMs", "version"}
    assert status["version"] == cppn_studio.__version__
    assert "not been built" in client.get("/").text


def test_recovery_prompt_is_answered_over_the_socket(device, tmp_path):
    crashed = _session(device, tmp_path)
    crashed.apply({"op": "set_layer", "id": crashed.doc.layers[0].id, "props": {"opacity": 0.25}})
    crashed.autosave()
    fresh = Session(device, tmp_path / "work2", tmp_path / "home", seed=1)
    with _client(create_app(fresh, None)) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        assert recv_json(ws, "state")["recovery"]["name"] == "Untitled"
        ws.send_json({"type": "recover", "accept": True})
        state = recv_json(ws, "state")
        assert "recovery" not in state and state["doc"]["layers"][0]["opacity"] == 0.25 and state["project"]["dirty"]


def test_an_unexpected_engine_failure_still_answers_the_client(served, monkeypatch):
    client, session, _ = served

    def boom(cmd, gesture=None):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(session, "apply", boom)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 3, "cmd": {"op": "set_layer", "id": "x", "props": {}}})
        error = recv_json(ws, "error")
        assert error["ack"] == 3 and "kaboom" in error["message"]
        assert recv_json(ws, "state")["ack"] == 3  # the UI is never left waiting for an acknowledgement


def test_hello_also_sends_app_metadata(served):
    client, _, _ = served
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        meta = recv_json(ws, "meta")
    tiny = next(p for p in meta["presets"] if p["name"] == "tiny")
    assert tiny == {"name": "tiny", "builtin": True, "net": {"widths": [512, 64, 3]}} and "luminosity" in meta["blendModes"]


def test_frames_carry_the_transform_they_were_rendered_under(served):
    client, session, _ = served
    from cppn_studio.net.coords import compose_affine, local_affine

    layer = session.doc.layers[0]
    buf = io.BytesIO()
    Image.new("L", (8, 8), 128).save(buf, format="PNG")
    asset = client.post("/api/assets?name=mask.png", content=buf.getvalue()).json()
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "set_layer", "id": layer.id, "props": {"transform": {"tx": 0.3, "rotation": 0.2, "scale": 1.5}}}})
        ws.send_json({"type": "cmd", "seq": 2, "cmd": {"op": "set_mask", "id": layer.id, "mask": {"asset": asset["id"], "linked": True, "transform": {"ty": 0.1}}}})
        recv_json(ws, "state")
        recv_json(ws, "state")
        ws.send_json({"type": "render", "layer": layer.id, "kind": "layer", "region": REGION, "req": 1})
        _, header, _ = recv(ws)
        current = session.doc.layers[0]
        assert header["toLocal"] == pytest.approx(local_affine(current.transform))
        ws.send_json({"type": "render", "layer": layer.id, "kind": "mask", "region": REGION, "req": 2})
        _, header, _ = recv(ws)
        assert header["toLocal"] == pytest.approx(compose_affine(local_affine(current.mask.transform), local_affine(current.transform)))


def test_frames_say_which_image_they_show(served):
    """A stroke can replace a mask (or a pixel layer) and its placement in one go. Until the new
    picture arrives, the UI has to know the one it holds was made from the old image."""
    client, session, _ = served
    layer = session.doc.layers[0]
    buf = io.BytesIO()
    Image.new("L", (8, 8), 128).save(buf, format="PNG")
    asset = client.post("/api/assets?name=mask.png", content=buf.getvalue()).json()
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "set_mask", "id": layer.id, "mask": {"asset": asset["id"], "invert": True}}})
        ws.send_json({"type": "cmd", "seq": 2, "cmd": {"op": "add_pixels"}})
        recv_json(ws, "state")
        paint = recv_json(ws, "state")["created"]
        ws.send_json({"type": "render", "layer": layer.id, "kind": "mask", "region": REGION, "req": 1})
        _, header, _ = recv(ws)
        assert (header["asset"], header["invert"]) == (asset["id"], True)
        ws.send_json({"type": "render", "layer": paint, "kind": "layer", "region": REGION, "req": 2})
        _, header, _ = recv(ws)
        assert header["asset"] == session.doc.layers[-1].asset
        ws.send_json({"type": "render", "layer": layer.id, "kind": "layer", "region": REGION, "req": 3})
        _, header, _ = recv(ws)
        assert "asset" not in header  # a network has no image behind it


def test_layers_are_copied_and_pasted_over_the_socket(served):
    client, session, _ = served
    layer = session.doc.layers[0]
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "copy", "layers": [layer.id]})
        assert recv_json(ws, "state")["copied"] == 1
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "paste_layers", "above": layer.id}})
        state = recv_json(ws, "state")
        assert state["created"] == state["doc"]["layers"][1]["id"] != layer.id
        assert state["undo"]["undoLabel"] == "Paste layer"


def test_the_pixels_in_a_selection_are_copied_over_the_socket(served):
    client, session, _ = served
    layer = session.doc.layers[0]
    box = {"shape": "rect", "box": [-0.5, -0.5, 0.5, 0.5]}
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "copy", "layers": [layer.id], "selection": box})
        assert recv_json(ws, "state")["copied"] == 1
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "paste_layers", "above": layer.id}})
        state = recv_json(ws, "state")
        pasted = state["doc"]["layers"][1]
        assert state["created"] == pasted["id"] and pasted["kind"] == "pixels"
        assert state["undo"]["undoLabel"] == "Paste"
        ws.send_json({"type": "copy", "layers": [layer.id], "selection": {"shape": "rect", "box": [9, 9, 10, 10]}})
        assert "nothing to copy" in recv_json(ws, "error")["message"]


def test_a_layers_training_history_can_be_fetched_and_its_training_reset(served):
    client, session, _ = served
    layer = session.doc.layers[0]
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 60, 30)).save(buf, format="PNG")
    asset = client.post("/api/assets?name=t.png", content=buf.getvalue()).json()["id"]
    session.apply({"op": "set_train", "id": layer.id, "props": {"resolution": 64, "objectives": [{"id": "img", "kind": "image", "asset": asset}]}})
    session.train_start(layer.id)
    session.train_run(60.0, until_step=7)
    session.train_stop()
    got = client.get(f"/api/layers/{layer.id}/history").json()
    assert got["step"] == 7 and [row[0] for row in got["history"]] == list(range(1, 8))
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        assert recv_json(ws, "state")["trainStates"] == {layer.id: 7}
        ws.send_json({"type": "train", "action": "reset", "layer": layer.id})
        assert recv_json(ws, "state")["trainStates"] == {}
    assert client.get(f"/api/layers/{layer.id}/history").json() == {"step": 0, "history": [], "events": []}


def test_a_setting_changed_during_a_run_is_reported_with_its_step(served):
    client, session, _ = served
    layer = session.doc.layers[0]
    session.apply({"op": "set_train", "id": layer.id, "props": {"resolution": 64, "objectives": [{"id": "v", "kind": "image", "source": "vignette"}]}})
    session.train_start(layer.id)
    session.train_run(60.0, until_step=4)
    session.train_pause()
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        assert recv_json(ws, "train_status")["events"] == []
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "set_train", "id": layer.id, "props": {"lr": 0.002}}})
        (event,) = recv_json(ws, "train_status")["events"]
    assert event["step"] == 4 and event["kind"] == "train" and event["text"] == "Learning rate 0.001 → 0.002"


@pytest.mark.parametrize("ending", [{"type": "undo"}, {"type": "cmd", "seq": 1, "cmd": {"op": "reseed", "id": "LAYER", "seed": 5}}, {"type": "cmd", "seq": 1, "cmd": {"op": "set_net", "id": "LAYER", "props": {"widths": [8, 8]}}}])
def test_the_window_is_told_when_an_edit_ends_the_run(served, ending):
    client, session, _ = served
    layer = session.doc.layers[0]
    session.apply({"op": "set_train", "id": layer.id, "props": {"resolution": 64, "objectives": [{"id": "v", "kind": "image", "source": "vignette"}]}})
    seen = []
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        ws.send_json({"type": "train", "action": "start", "layer": layer.id})
        while recv_json(ws, "train_status")["status"] != "running":
            pass
        if "cmd" in ending:
            ending = {**ending, "cmd": {**ending["cmd"], "id": layer.id}}
        ws.send_json(ending)  # each of these ends the run

        def listen():
            while not seen or seen[-1] == "running":
                seen.append(recv_json(ws, "train_status")["status"])

        waiting = threading.Thread(target=listen, daemon=True)
        waiting.start()
        waiting.join(10)
        # "idle" when the undo came after the run's first step: the run itself is what was undone
        assert seen and seen[-1] in ("stopped", "idle"), "the window still believes the layer is training"


def test_requests_from_other_sites_are_refused(served):
    """A web page open in the user's browser must not be able to drive the engine."""
    client, _, _ = served
    assert client.get("/api/status").status_code == 200
    assert client.get("/api/status", headers={"origin": "http://localhost:5173"}).status_code == 200
    assert client.get("/api/status", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 403  # DNS rebinding
    assert client.post("/api/assets?name=a.png", content=b"x", headers={"origin": "https://evil.example"}).status_code == 403
    with pytest.raises(Exception):
        with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}) as ws:
            ws.send_json({"type": "hello"})
            ws.receive()


def test_a_failed_export_or_variation_always_reports_back(served, tmp_path, monkeypatch):
    client, session, _ = served
    options = {"width": 300, "height": 200, "dpi": 300, "format": "tiff16", "supersample": 1, "alpha": False, "tile": 64}

    def boom(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(server_module, "export_document", boom)
    monkeypatch.setattr(server_module, "render_layer", boom)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "export", "path": str(tmp_path / "out.tif"), "options": options})
        assert "CUDA out of memory" in recv_json(ws, "error")["message"]
        ws.send_json({"type": "variations", "layer": session.doc.layers[0].id, "mode": "seed", "count": 2, "size": 16, "req": 1})
        assert "CUDA out of memory" in recv_json(ws, "error")["message"]


def test_mask_frames_are_not_inverted_so_the_toggle_needs_no_render(served):
    client, session, _ = served
    layer_id = session.doc.layers[0].id
    buf = io.BytesIO()
    Image.new("L", (8, 8), 64).save(buf, format="PNG")
    asset = client.post("/api/assets?name=mask.png", content=buf.getvalue()).json()
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "set_mask", "id": layer_id, "mask": {"asset": asset["id"], "channel": "luma"}}})
        plain = recv_json(ws, "state")
        ws.send_json({"type": "cmd", "seq": 2, "cmd": {"op": "set_mask_props", "id": layer_id, "props": {"invert": True}}})
        inverted = recv_json(ws, "state")
        assert inverted["doc"]["layers"][0]["mask"]["invert"] and inverted["maskKeys"] == plain["maskKeys"]
        ws.send_json({"type": "render", "layer": layer_id, "kind": "mask", "region": REGION, "req": 5})
        _, header, pixels = recv(ws)
        assert abs(pixels[len(pixels) // 2 + 30] - 64) <= 2


def test_every_state_says_which_edit_it_includes(served):
    """So the UI can ignore a state that is older than edits it has already shown."""
    client, session, _ = served
    layer_id = session.doc.layers[0].id
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "seq": 3})
        assert recv_json(ws, "state")["ack"] == 3
        ws.send_json({"type": "cmd", "seq": 4, "cmd": {"op": "set_layer", "id": layer_id, "props": {"opacity": 0.5}}})
        assert recv_json(ws, "state")["ack"] == 4
        ws.send_json({"type": "undo"})
        assert recv_json(ws, "state")["ack"] == 4


def test_a_render_with_nothing_to_draw_still_answers(served):
    client, session, _ = served
    layer_id = session.doc.layers[0].id
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "render", "layer": layer_id, "kind": "mask", "region": REGION, "req": 8})
        assert recv_json(ws, "render_none") == {"type": "render_none", "layer": layer_id, "kind": "mask", "req": 8}
        ws.send_json({"type": "render", "layer": "gone", "kind": "layer", "region": REGION, "req": 9})
        assert recv_json(ws, "render_none")["req"] == 9


def test_presets_are_saved_listed_drawn_and_deleted(served):
    client, session, _ = served
    layer_id = session.doc.layers[0].id
    session.apply({"op": "set_net", "id": layer_id, "props": {"inputs": ["x", "sin(4*y)"], "coord_scale": 3.0}})
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "preset", "action": "save", "name": "  my   stripes ", "layer": layer_id})
        mine = next(p for p in recv_json(ws, "meta")["presets"] if not p["builtin"])
        assert mine["name"] == "my stripes" and mine["net"]["inputs"] == ["x", "sin(4*y)"] and mine["net"]["coord_scale"] == 3.0
        assert "seed" not in mine["net"] and "image_inputs" not in mine["net"]
        ws.send_json({"type": "preset", "action": "save", "name": "tiny", "layer": layer_id})
        assert "built-in" in recv_json(ws, "error")["message"]
        ws.send_json({"type": "variations", "layer": layer_id, "mode": "preset", "size": 16, "req": 4})
        names = recv_json(ws, "variations")["names"]
        assert names[0] == "Soft Colors" and "default" in names and names[-1] == "my stripes"
        seen = set()
        while len(seen) < len(names):
            msg = recv(ws)
            if msg[0] == "frame" and msg[1]["kind"] == "variation":
                seen.add(msg[1]["index"])
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "set_net", "id": layer_id, "props": mine["net"]}})  # applying one
        assert recv_json(ws, "state")["doc"]["layers"][0]["net"]["inputs"] == ["x", "sin(4*y)"]
        ws.send_json({"type": "preset", "action": "delete", "name": "my stripes"})
        assert all(p["builtin"] for p in recv_json(ws, "meta")["presets"])


def test_preset_thumbnails_are_drawn_from_the_recipes_the_ui_sends(served):
    client, session, _ = served
    layer_id = session.doc.layers[0].id
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        moire = next(p for p in recv_json(ws, "meta")["presets"] if p["name"] == "Acid Moire")
        assert moire["weights"] is True and "weights" not in moire["net"]
        items = [
            {"name": "Acid Moire", "net": moire["net"], "z": moire["z"]},
            {"name": "Acid Moire", "net": {**moire["net"], "coord_scale": 9.0}, "z": moire["z"]},  # zoom locked elsewhere
            {"name": "broken", "net": {"widths": []}},
            {"name": "tiny", "net": {"widths": [16, 3]}},
        ]
        ws.send_json({"type": "variations", "layer": layer_id, "mode": "preset", "size": 16, "req": 9, "items": items})
        assert recv_json(ws, "variations")["names"] == ["Acid Moire", "Acid Moire", "broken", "tiny"]
        frames = {}
        while 3 not in frames:
            msg = recv(ws)
            if msg[0] == "frame" and msg[1]["kind"] == "variation":
                frames[msg[1]["index"]] = msg[2]
        assert sorted(frames) == [0, 1, 3] and frames[0] != frames[1]

        # the first tile is the picture the preset gives when applied
        # (sent as the UI sends it: applied from here, it could change the network while the engine draws it)
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "apply_preset", "id": layer_id, "name": "Acid Moire", "props": moire["net"], "z": moire["z"]}})
        ws.send_json({"type": "variations", "layer": layer_id, "mode": "preset", "size": 16, "req": 10, "items": items[:1]})
        ws.send_json({"type": "variations", "layer": layer_id, "mode": "z", "count": 1, "scale": 0, "size": 16, "req": 11})
        tile = same = None
        while same is None:
            msg = recv(ws)
            if msg[0] == "frame" and msg[1]["kind"] == "variation":
                tile, same = (msg[2], None) if msg[1]["req"] == 10 else (tile, msg[2])
        assert tile == same


def test_the_page_is_always_checked_for_a_newer_build(device, tmp_path):
    """A browser left to guess keeps showing the old UI for a while after a rebuild."""
    ui = tmp_path / "ui"
    (ui / "assets").mkdir(parents=True)
    (ui / "index.html").write_text("<html></html>")
    (ui / "assets" / "index-abc.js").write_text("1")
    with _client(create_app(_session(device, tmp_path), ui)) as client:
        assert client.get("/").headers["cache-control"] == "no-cache"
        assert client.get("/index.html").headers["cache-control"] == "no-cache"
        assert "no-cache" not in client.get("/assets/index-abc.js").headers.get("cache-control", "")  # named by its contents


def test_meta_carries_the_effect_catalogue(served):
    client, _, _ = served
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        meta = recv_json(ws, "meta")
    blur = next(e for e in meta["effects"] if e["kind"] == "blur")
    assert len(blur["passes"]) == 2 and blur["icon"].lstrip().startswith("<svg")


def test_a_layers_weights_can_be_fetched(served):
    client, session, _ = served
    layer = session.doc.layers[0]
    got = client.get(f"/api/layers/{layer.id}/weights").json()
    assert got["layers"][0]["cols"] == len(got["inputs"]) and got["outputs"] == ["r", "g", "b"]
    assert client.get("/api/layers/nope/weights").status_code == 404


def test_starting_weight_previews_draw_each_way_from_the_layers_seed(served):
    client, session, _ = served
    layer_id = session.doc.layers[0].id
    before = session.doc.layers[0].net.init
    items = [
        {"name": "classic", "net": {"init": "classic"}},
        {"name": "normal", "net": {"init": "normal", "init_weight": 4.0, "init_bias": 1.0}},
        {"name": "sparse", "net": {"init": "sparse", "init_k": 2}},
        {"name": "bad", "net": {"widths": [3]}},  # only starting-weight settings are drawn
        {"name": "now", "net": {"init": "classic", "init_groups": {"hidden": {"dist": "sparse", "spread": 4}}}},
    ]
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "variations", "layer": layer_id, "mode": "init", "size": 24, "req": 9, "items": items})
        info = recv_json(ws, "variations")
        assert info["names"] == ["classic", "normal", "sparse", "bad", "now"]
        assert info["items"][3] is None and all(item is not None for item in info["items"][:3])
        frames = {}
        while len(frames) < 4:
            msg = recv(ws)
            if msg[0] == "frame" and msg[1]["kind"] == "variation":
                frames[msg[1]["index"]] = msg[2]
        assert frames[0] != frames[1] != frames[2]
        assert frames[4] != frames[0]
    assert session.doc.layers[0].net.init == before


def test_an_edit_that_fails_is_logged_not_shown(served):
    client, session, _ = served
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 2, "cmd": {"op": "set_net", "id": session.doc.layers[0].id, "props": {"widths": []}}})
        error = recv_json(ws, "error")
        assert error["quiet"] is True and error["ack"] == 2  # the UI still hears back, but shows nothing
        recv_json(ws, "state")
    log = (session.home / "logs" / "errors.log").read_text(encoding="utf-8")
    assert "widths" in log and "set_net" in log


def test_a_crash_in_the_ui_is_logged(served):
    client, session, _ = served
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "ui_error", "what": "Weights", "error": "TypeError: nope\n    at draw (index.js:1:2)" + "x" * 50_000,
                      "build": "abc123", "view": "network tab", "steps": ["train start", "set_net widths"]})
        ws.send_json({"type": "ui_error", "what": None, "error": {"odd": 1}})  # whatever comes is taken
        ws.send_json({"type": "hello"})
        recv_json(ws, "state")
    log = (session.home / "logs" / "errors.log").read_text(encoding="utf-8")
    assert f"UI: Weights (v{__version__}, build abc123)\nOpen: network tab\nLast: train start → set_net widths\nTypeError" in log
    assert "TypeError: nope\n    at draw (index.js:1:2)" in log and "odd" in log
    assert len(log) < 20_000  # one error cannot fill the log


def test_opening_a_file_that_fails_is_shown(served, tmp_path):
    client, session, _ = served
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "open", "path": str(tmp_path / "missing.cppn")})
        error = recv_json(ws, "error")
        assert not error.get("quiet")


def test_an_undo_is_numbered_in_the_state_that_has_it_even_when_it_fails(served, monkeypatch):
    client, session = served[0], served[1]
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        assert recv_json(ws, "state")["stepped"] == 0
        ws.send_json({"type": "undo", "asked": 1})
        assert recv_json(ws, "state")["stepped"] == 1
        monkeypatch.setattr(session, "redo", lambda: 1 / 0)
        ws.send_json({"type": "redo", "asked": 2})
        assert recv_json(ws, "state")["stepped"] == 2


def test_a_window_says_which_selection_pictures_it_remembers_until_it_closes(served):
    client, session = served[0], served[1]
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        recv_json(ws, "state")
        ws.send_json({"type": "remember", "pictures": ["aa"]})
        ws.send_json({"type": "undo", "asked": 1})
        recv_json(ws, "state")
        assert list(session.remembered.values()) == [{"aa"}]
    deadline = time.time() + 5
    while session.remembered and time.time() < deadline:
        time.sleep(0.01)
    assert not session.remembered


def test_a_merge_draws_waiting_pictures_says_how_far_it_is_and_leaves_its_note(served, monkeypatch):
    import cppn_studio.app.merge as merge

    client, session, _ = served
    session.apply({"op": "add_cppn", "id": "b", "seed": 2})
    session.apply({"op": "add_cppn", "id": "c", "seed": 3})
    for i, blend in (("b", "multiply"), ("c", "screen")):
        session.apply({"op": "set_layer", "id": i, "props": {"blend": blend}})
    monkeypatch.setattr(merge, "TILE", 500)
    monkeypatch.setattr(server_module, "MERGE_STATUS_EVERY_S", 0.0)
    first = session.doc.layers[0].id
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "merge_layers", "ids": ["b", "c"]}})
        ws.send_json({"type": "render", "layer": first, "kind": "thumb", "region": REGION, "req": 1})
        ws.send_json({"type": "cmd", "seq": 2, "cmd": {"op": "set_layer", "id": first, "props": {"opacity": 0.5}}})
        got, states = [], 0
        while states < 2:
            msg = recv(ws)
            if msg[0] == "json" and msg[1]["type"] == "notice":
                got.append(msg[1]["message"])
            if msg[0] == "json" and msg[1]["type"] == "state":
                states += 1
                got.append((msg[1]["ack"], msg[1].get("created"), len(msg[1]["doc"]["layers"])))
    assert got[0].startswith("Merging… ") and got[0].endswith("%")
    note = got.index("Merged. The picture changed: merged layers were blending with layers below them.")
    assert got[note + 1 :] == [(1, "b", 2), (2, None, 2)]


def test_a_group_is_drawn_as_what_it_holds(served):
    """Its picture and its mask, for the small views of goals and masks: the canvas composites the members itself."""
    client, session, _ = served
    a = session.doc.layers[0].id
    b = session.apply({"op": "add_text", "props": {"text": "Bloom", "color": "#ff0000"}, "transform": {"tx": -0.9}})
    session.apply({"op": "group", "ids": [a, b], "id": "g"})
    session.apply({"op": "set_layer", "id": "g", "props": {"opacity": 0.5, "blend": "multiply"}})
    session.apply({"op": "set_mask", "id": "g", "mask": {"layer": b, "channel": "alpha"}})
    region = Region(**REGION)
    want = composite_region(session.doc, region, session.ctx, within="g").cpu().numpy() * 255
    with client.websocket_connect("/ws") as ws:
        for req, kind in enumerate(("layer", "thumb", "mask"), 1):
            ws.send_json({"type": "render", "layer": "g", "kind": kind, "region": REGION, "req": req})
            _, header, pixels = recv(ws)
            assert header["final"] and header["key"] == session.state()["maskKeys" if kind == "mask" else "renderKeys"]["g"]
            if kind != "mask":
                got = np.frombuffer(pixels, np.uint8).reshape(40, 60, -1)
                assert np.abs(got.astype(np.float64) - want[..., : got.shape[-1]]).max() <= 1.0
                assert header["toLocal"] == [1, 0, 0, 1, 0, 0]
    assert client.get("/api/layers/g/mask").status_code == 200
def test_an_export_asked_for_during_a_merge_is_of_the_merged_document(served, monkeypatch, tmp_path):
    import cppn_studio.app.merge as merge

    client, session, _ = served
    session.apply({"op": "add_cppn", "id": "b", "seed": 2})
    session.apply({"op": "add_cppn", "id": "c", "seed": 3})
    exported = []
    monkeypatch.setattr(server_module, "export_document", lambda doc, *a: exported.append([l.id for l in doc.layers]))
    asked, tiles = threading.Event(), merge.iter_tiles

    def slowly(region, tile):
        asked.wait(10)  # the export is queued before the first tile
        return tiles(region, 200)

    monkeypatch.setattr(merge, "iter_tiles", slowly)
    first = session.doc.layers[0].id
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "merge_layers", "ids": ["b", "c"]}})
        ws.send_json({"type": "export", "path": str(tmp_path / "x.png"), "options": {"width": 30, "height": 20}})
        ws.send_json({"type": "render", "layer": first, "kind": "thumb", "region": REGION, "req": 1})
        ws.send_json({"type": "cancel_export_probe"})  # answered by the event loop, so the export is queued by then
        assert recv_json(ws, "error")["quiet"]
        asked.set()
        order = []
        while "export_done" not in order:
            kind, msg = recv(ws)[:2]
            order.append(msg["type"] if kind == "json" else "picture")
    assert exported == [[first, "b"]]
    assert order.index("picture") < order.index("state") < order.index("export_done")  # the canvas is still drawn meanwhile
