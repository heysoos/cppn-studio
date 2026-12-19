"""A failing autosave tells the open windows once per streak of failures; a good one re-arms it."""

import time
from concurrent.futures import Future

from fastapi.testclient import TestClient

from cppn_studio.app.main import Autosaver
from cppn_studio.app.server import create_app
from cppn_studio.app.session import Session


class _Worker:
    def submit(self, fn, command=False):
        done = Future()
        try:
            done.set_result(fn())
        except Exception as e:
            done.set_exception(e)
        return done


class _Session:
    def __init__(self):
        self.fail = True

    def autosave(self):
        if self.fail:
            raise OSError("disk full")


def test_a_failing_autosave_notifies_once_until_one_succeeds():
    session, told = _Session(), []
    saver = Autosaver(session, _Worker(), notify=told.append)
    for _ in range(3):
        saver.attempt()
    assert told == ["Autosave failed: disk full"]
    session.fail = False
    saver.attempt()
    session.fail = True
    saver.attempt()
    assert told == ["Autosave failed: disk full"] * 2


def test_autosaver_without_a_listener_still_survives_failures():
    saver = Autosaver(_Session(), _Worker())
    saver.attempt()


def test_engine_notice_reaches_connected_windows(device, tmp_path):
    session = Session(device, tmp_path / "work", tmp_path / "home", seed=1)
    app = create_app(session, None, mads_per_sec=1e15)
    try:
        with TestClient(app, base_url="http://127.0.0.1", headers={"host": "127.0.0.1"}) as client:
            with client.websocket_connect("/ws") as ws:
                ws.send_json({"type": "hello", "seq": 0})
                deadline = time.time() + 10
                while not app.state.engine.connections and time.time() < deadline:
                    time.sleep(0.02)
                app.state.engine.notify("Autosave failed: disk full")
                seen = []
                while not seen or seen[-1].get("type") != "notice":
                    seen.append(ws.receive_json())
                assert seen[-1] == {"type": "notice", "message": "Autosave failed: disk full", "kind": "error"}
    finally:
        app.state.worker.stop()
