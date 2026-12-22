import base64
import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from cppn_studio.mcp.server import Server
from cppn_studio.mcp.studio import Studio, StudioError


def _png_file(path, size=64):
    y, x = np.mgrid[0:size, 0:size] / size
    Image.fromarray((np.stack([x, y, 1 - x], -1) * 255).astype(np.uint8)).save(path)
    return path


@pytest.fixture
def studio(device, tmp_path):
    s = Studio(device, tmp_path / "work", presets_home=tmp_path / "home", seed=4)
    s.call("new_project", {"width": 600, "height": 400})
    return s


def _image(content):
    item = next(c for c in content if c["type"] == "image")
    return Image.open(io.BytesIO(base64.b64decode(item["data"])))


def _text(content):
    return "\n".join(c["text"] for c in content if c["type"] == "text")


def _layer(studio):
    return studio.session.doc.layers[0].id


def test_render_returns_a_picture_of_the_canvas_at_the_asked_size(studio):
    image = _image(studio.call("render", {"width": 240}))
    assert image.size == (240, 160)
    assert np.asarray(image.convert("RGB")).std() > 1  # a pattern, not a blank


def test_render_can_save_a_png(studio, tmp_path):
    out = tmp_path / "shots" / "a.png"
    studio.call("render", {"width": 120, "save_to": str(out)})
    assert Image.open(out).size == (120, 80)


def test_commands_in_one_call_are_one_undo_step(studio):
    lid = _layer(studio)
    before = studio.session.doc.layers[0].opacity
    studio.call("apply", {"commands": [
        {"op": "set_layer", "id": lid, "props": {"opacity": 0.5}},
        {"op": "reseed", "id": lid, "seed": 99},
    ]})  # fmt: skip
    assert studio.session.doc.layers[0].opacity == 0.5 and studio.session.doc.layers[0].net.seed == 99
    studio.call("undo", {})
    assert studio.session.doc.layers[0].opacity == before and studio.session.doc.layers[0].net.seed != 99


def test_a_failing_command_undoes_the_ones_before_it_and_says_which_failed(studio):
    lid = _layer(studio)
    with pytest.raises(StudioError, match="command 2"):
        studio.call("apply", {"commands": [{"op": "set_layer", "id": lid, "props": {"opacity": 0.5}}, {"op": "nonsense"}]})
    assert studio.session.doc.layers[0].opacity == 1.0


def test_adding_a_layer_reports_its_id(studio):
    text = _text(studio.call("apply", {"commands": [{"op": "add_cppn"}]}))
    assert studio.session.doc.layers[1].id in text


def test_variations_come_back_as_one_sheet_and_leave_the_document_alone(studio):
    lid = _layer(studio)
    before = json.dumps(studio.session.state()["doc"], sort_keys=True)
    undo_before = studio.session.state()["undo"]
    content = studio.call("try_variations", {
        "width": 120, "columns": 2,
        "variations": [{"label": f"seed {n}", "commands": [{"op": "reseed", "id": lid, "seed": n}]} for n in (1, 2, 3)],
    })  # fmt: skip
    sheet = _image(content)
    assert sheet.width >= 240 and sheet.height >= 160
    assert json.dumps(studio.session.state()["doc"], sort_keys=True) == before
    assert studio.session.state()["undo"] == undo_before
    tiles = np.asarray(sheet.convert("RGB"), dtype=float)
    assert np.abs(tiles[20:60, 20:100] - tiles[20:60, 140:220]).mean() > 2  # different seeds, different pictures


def test_a_preset_is_applied_by_name(studio):
    names = _text(studio.call("list_presets", {}))
    assert "fourier" in names
    studio.call("apply_preset", {"layer": _layer(studio), "name": "tiny"})
    from cppn_studio.net.presets import PRESETS

    assert studio.session.doc.layers[0].net.widths == list(PRESETS["tiny"])
    with pytest.raises(StudioError, match="no preset"):
        studio.call("apply_preset", {"layer": _layer(studio), "name": "nope"})


def test_training_toward_an_image_returns_the_result(studio, tmp_path):
    lid = _layer(studio)
    asset = json.loads(_text(studio.call("import_image", {"path": str(_png_file(tmp_path / "t.png"))})))["id"]
    studio.call("apply", {"commands": [
        {"op": "set_net", "id": lid, "props": {"widths": [32, 16], "z_dim": 4}},
        {"op": "set_train", "id": lid, "props": {"resolution": 64, "objectives": [{"id": "img", "kind": "image", "asset": asset}]}},
    ]})  # fmt: skip
    first = json.loads(_text(studio.call("train", {"layer": lid, "steps": 5})))
    content = studio.call("train", {"layer": lid, "steps": 150})
    second = json.loads(_text(content))
    assert second["steps"] == 150 and first["steps"] == 5
    assert all(isinstance(v["loss"], float) and v["loss"] == v["loss"] and abs(v["loss"]) != float("inf") for v in (first, second))  # a real loss each time
    assert _image(content).width == 512
    assert studio.session.trainer.status == "stopped"  # nothing keeps running between calls


def test_saving_never_overwrites_unless_told_to(studio, tmp_path):
    path = tmp_path / "a.cppn"
    studio.call("save_project", {"path": str(path)})
    with pytest.raises(StudioError, match="already exists"):
        studio.call("save_project", {"path": str(path)})
    studio.call("save_project", {"path": str(path), "overwrite": True})
    studio.call("open_project", {"path": str(path)})
    assert "600 x 400" in _text(studio.call("get_document", {}))


def test_the_apps_recovery_file_is_never_touched(device, tmp_path):
    home = tmp_path / "home"
    (home / "recovery").mkdir(parents=True)
    (home / "recovery" / "recovery.cppn").write_bytes(b"the user's unsaved work")
    (home / "recovery" / "recovery.json").write_text('{"name": "x", "path": null, "savedAt": "now"}')
    s = Studio(device, tmp_path / "work", presets_home=home)
    s.call("save_project", {"path": str(tmp_path / "b.cppn")})
    assert (home / "recovery" / "recovery.cppn").read_bytes() == b"the user's unsaved work"


def test_export_writes_the_file(studio, tmp_path):
    out = tmp_path / "out.png"
    studio.call("export", {"path": str(out), "width": 300, "format": "png8"})
    assert Image.open(out).size == (300, 200)


# ------------------------------------------------------------------ protocol


def test_the_server_speaks_mcp(studio):
    server = Server(studio)
    init = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}}})
    assert init["result"]["protocolVersion"] == "2025-06-18" and "tools" in init["result"]["capabilities"]
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tools = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
    assert {"render", "apply", "try_variations", "train", "open_project", "save_project"} <= {t["name"] for t in tools}
    assert all(t["inputSchema"]["type"] == "object" and t["description"] for t in tools)
    ok = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "render", "arguments": {"width": 96}}})
    assert ok["result"]["isError"] is False and ok["result"]["content"][0]["type"] == "image"
    bad = server.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "apply", "arguments": {"commands": [{"op": "nope"}]}}})
    assert bad["result"]["isError"] is True and "nope" in bad["result"]["content"][0]["text"]
    assert server.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "missing", "arguments": {}}})["result"]["isError"]
    assert server.handle({"jsonrpc": "2.0", "id": 6, "method": "bogus"})["error"]["code"] == -32601


def test_the_command_starts_a_server_on_stdio(tmp_path):
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    done = subprocess.run(
        [sys.executable, "-m", "cppn_studio.cli", "mcp"],
        input="".join(json.dumps(m) + "\n" for m in lines).encode(),
        capture_output=True,
        timeout=120,
        env={**os.environ, "CPPN_STUDIO_HOME": str(tmp_path / "home")},
    )
    replies = [json.loads(line) for line in done.stdout.decode().splitlines() if line.strip()]
    assert [r["id"] for r in replies] == [1, 2]
    assert replies[1]["result"]["tools"]


# ---------------------------------------------------------------- a light server, the engine on demand


def test_the_server_starts_without_loading_pytorch():
    """An open Claude session keeps its MCP server for as long as it is open: idle, it must cost little."""
    code = "import sys; import cppn_studio.cli; from cppn_studio.mcp import server; print('torch' in sys.modules, 'numpy' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=120)
    assert done.stdout.decode().split() == ["False", "False"], done.stderr.decode()


@pytest.fixture
def engine(tmp_path, monkeypatch):
    from cppn_studio.mcp.server import Engine

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("CPPN_STUDIO_HOME", str(tmp_path / "home"))
    e = Engine(tmp_path / "work", idle=None)
    yield e
    e.close()


def test_listing_the_tools_starts_no_engine(engine):
    server = Server(engine)
    assert server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})["result"]["serverInfo"]
    assert server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
    assert server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "missing"}})["result"]["isError"]
    assert engine.proc is None


def test_a_stopped_engine_brings_the_document_back(engine, tmp_path):
    engine.call("new_project", {"width": 300, "height": 200})
    layer = json.loads(_text(engine.call("get_document", {})[1:]))["layers"][0]["id"]
    engine.call("apply", {"commands": [{"op": "reseed", "id": layer, "seed": 7}]})
    before = _text(engine.call("get_document", {})[1:])
    picture = _image(engine.call("render", {"width": 96}))
    first = engine.proc

    assert engine.stop() is True
    assert first.poll() is not None and engine.proc is None

    back = engine.call("get_document", {})
    assert _text(back[1:2]) == before
    assert "restarted" in back[-1]["text"]  # the caller is told why undo has nothing left
    assert np.array_equal(np.asarray(_image(engine.call("render", {"width": 96}))), np.asarray(picture))
    assert "nothing to undo" in _text(engine.call("undo", {}))
    assert "restarted" not in json.dumps(engine.call("get_document", {}))  # said once


def test_a_saved_project_keeps_its_name_through_a_stop(engine, tmp_path):
    engine.call("new_project", {"width": 300, "height": 200})
    engine.call("save_project", {"path": str(tmp_path / "kept.cppn")})
    engine.stop()
    assert _text(engine.call("get_document", {})).startswith("kept.cppn")


def test_an_idle_engine_stops_by_itself(tmp_path, monkeypatch):
    import time

    from cppn_studio.mcp.server import Engine

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("CPPN_STUDIO_HOME", str(tmp_path / "home"))
    e = Engine(tmp_path / "work", idle=1.0)
    try:
        e.call("new_project", {"width": 300, "height": 200})
        proc = e.proc
        deadline = time.monotonic() + 60
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        assert proc.poll() is not None and e.proc is None
    finally:
        e.close()


def test_closing_the_server_stops_its_engine(tmp_path):
    """The engine is a child process: when Claude closes the server, nothing is left running."""
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "new_project", "arguments": {"width": 200, "height": 100}}},
    ]
    env = {**os.environ, "CPPN_STUDIO_HOME": str(tmp_path / "home"), "CUDA_VISIBLE_DEVICES": "-1"}
    # the engine inherits stderr: if it outlived the server, this would wait for it and time out
    done = subprocess.run(
        [sys.executable, "-m", "cppn_studio.cli", "mcp"],
        input="".join(json.dumps(m) + "\n" for m in lines).encode(),
        capture_output=True,
        timeout=120,
        env=env,
    )
    replies = [json.loads(line) for line in done.stdout.decode().splitlines() if line.strip()]
    assert [r["id"] for r in replies] == [1, 2] and replies[1]["result"]["isError"] is False, done.stderr.decode()[-2000:]


def _said(engine, name, **args):
    return "\n".join(c["text"] for c in engine.call(name, args) if c["type"] == "text")


def test_images_no_layer_uses_survive_a_stop(engine, tmp_path):
    from cppn_studio.mcp.server import RESTARTED

    unused = json.loads(_said(engine, "import_image", path=str(_png_file(tmp_path / "a.png"))))["id"]
    removed = json.loads(_said(engine, "import_image", path=str(_png_file(tmp_path / "b.png", 48))))["id"]
    layer = _said(engine, "apply", commands=[{"op": "add_image", "asset": removed}]).split()[-1]
    engine.call("apply", {"commands": [{"op": "remove_layer", "id": layer}]})
    for _ in range(2):  # and the stop after that
        assert engine.stop()
        assert RESTARTED in _said(engine, "get_document")
    assert "new layer ids" in _said(engine, "apply", commands=[{"op": "add_image", "asset": unused}])
    assert engine.stop()
    assert "new layer ids" in _said(engine, "apply", commands=[{"op": "add_image", "asset": removed}])


def test_a_saved_file_holds_only_the_images_in_use(studio, tmp_path):
    import zipfile

    used = json.loads(_text(studio.call("import_image", {"path": str(_png_file(tmp_path / "a.png"))})))["id"]
    studio.call("import_image", {"path": str(_png_file(tmp_path / "b.png", 48))})
    studio.call("apply", {"commands": [{"op": "add_image", "asset": used}]})
    studio.call("save_project", {"path": str(tmp_path / "p.cppn")})
    names = zipfile.ZipFile(tmp_path / "p.cppn").namelist()
    assert [n for n in names if n.startswith("assets/")] == [f"assets/{used}.png"]


def test_duplicating_layers_reports_every_copy(studio):
    s = studio.session
    a = _layer(studio)
    b = s.apply({"op": "add_cppn"})

    def apply(*commands):
        said = _text(studio.call("apply", {"commands": list(commands)}))
        return said.split("new layer ids: ")[1].split(", ")

    def copied(layer_id):  # the copy stands right above its layer
        ids = [l.id for l in s.doc.layers]
        return ids[ids.index(layer_id) + 1]

    made = apply({"op": "duplicate_layers", "copies": [{"id": b}, {"id": a}]})
    assert made == [copied(b), copied(a)]  # in the order asked for
    twice = apply({"op": "duplicate_layers", "copies": [{"id": a}, {"id": a, "copy": "mine"}]})
    assert len(set(twice)) == 2 and twice[1] == "mine" == copied(a) and all(s.find_layer(i) for i in twice)
    mixed = apply({"op": "add_cppn"}, {"op": "duplicate_layers", "copies": [{"id": a}, {"id": b}]}, {"op": "set_layer", "id": a, "props": {"opacity": 0.5}}, {"op": "duplicate_layer", "id": b})
    assert len(mixed) == 4 and mixed[3] == copied(b) and len(set(mixed)) == 4
    # what the UI is told of a command is as before: one id
    assert s.apply({"op": "duplicate_layers", "copies": [{"id": a}, {"id": b}]}) == copied(b)


_DEEP = b"[" * 200_000


@pytest.mark.parametrize(
    "line, code",
    [
        (b"[1,2]", -32600),
        (b'"x"', -32600),
        (b"7", -32600),
        (b"null", -32600),
        (b'[{"jsonrpc":"2.0","id":1,"method":"ping"}]', -32600),
        (b'{"jsonrpc":"2.0","id":1}', -32600),
        (b'{"jsonrpc":"2.0","id":1,"method":["ping"]}', -32600),
        (b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":[1]}', -32602),
        (b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":"x"}', -32602),
        (b"{oops", -32700),
        (b"\xff\xfe\x00", -32700),
        (_DEEP, -32700),
        (b'{"id":1,"method":"ping","params":' + b"[" * 200_000 + b"]" * 200_000 + b"}", -32700),
    ],
    ids=lambda v: v[:24].decode("latin-1") if isinstance(v, bytes) else None,
)
def test_a_line_that_is_no_request_is_refused(studio, line, code):
    reply = json.loads(Server(studio).answer(line))
    assert reply["error"]["code"] == code


def test_a_notification_is_not_answered(studio):
    server = Server(studio)
    assert server.answer(b'{"jsonrpc":"2.0","method":"notifications/initialized"}') is None
    assert server.answer(b'{"jsonrpc":"2.0","method":"notifications/x","params":[1]}') is None


def test_nothing_sent_ends_the_server_or_its_document(tmp_path):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "CPPN_STUDIO_HOME": str(tmp_path / "home")}
    call = lambda n, name, args: json.dumps({"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {"name": name, "arguments": args}}).encode()  # noqa: E731
    lines = [
        call(1, "new_project", {"width": 321, "height": 200}),
        b"[1,2]", b'"x"', _DEEP, b"\xff", b"\r", b'{"id":{"a":[1]},"method":"ping"}',
        b'{"id":2,"method":"tools/call","params":{"name":["a"],"arguments":{}}}',
        call(3, "render", [1]), call(4, "render", "abc"), call(5, "render", {"width": "wide"}), call(6, "render", {"nope": 1}),
        call(7, "apply", {"commands": [1, None]}), call(8, "apply", {"commands": 5}), call(9, "try_variations", {"variations": [3]}),
        call(10, "export", {"path": "\x00"}), call(11, "get_document", {}),
    ]  # fmt: skip
    done = subprocess.run([sys.executable, "-m", "cppn_studio.cli", "mcp"], input=b"\n".join(lines) + b"\n", capture_output=True, timeout=180, env=env)
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert done.returncode == 0, done.stderr.decode()[-2000:]
    assert [r["id"] for r in replies] == [1, None, None, None, None, {"a": [1]}, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert all(r["result"]["isError"] for r in replies if isinstance(r["id"], int) and 2 <= r["id"] <= 10)
    assert "321 x 200" in replies[-1]["result"]["content"][0]["text"]


def test_weights_are_drawn_group_by_group(studio):
    lid = _layer(studio)
    set_groups = lambda groups: studio.call("apply", {"commands": [{"op": "set_net", "id": lid, "props": {"init_groups": groups}}]})
    set_groups({"hidden": {"dist": "sparse", "k": 2}})
    entry = {"dist": "sparse", "spread": 1.0, "per": "none", "nu": 3.0, "k": 2}
    assert studio.session.doc.layers[0].net.init_groups == {"hidden": entry}
    for bad in ({"biases": {"dist": "sparse"}}, {"middle": {}}, {"hidden": {"spread": -1}}, {"hidden": {"width": 1}}):
        with pytest.raises(StudioError, match="init_groups"):
            set_groups(bad)
    assert studio.session.doc.layers[0].net.init_groups == {"hidden": entry}
