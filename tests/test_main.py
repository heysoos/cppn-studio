import socket
import time

import httpx

import cppn_studio.app.main as app_main
from cppn_studio.app.main import Autosaver, free_port, start_server
from cppn_studio.app.server import create_app
from cppn_studio.app.session import Session
from cppn_studio.cli import main


def test_free_port_can_be_bound():
    port = free_port()
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))


def test_server_starts_on_loopback_and_stops(device, tmp_path):
    session = Session(device, tmp_path / "work", tmp_path / "home", seed=1)
    port = free_port()
    server, thread = start_server(create_app(session, None, mads_per_sec=1e15), port)
    try:
        assert httpx.get(f"http://127.0.0.1:{port}/api/status").json()["device"] == device.type
    finally:
        server.should_exit = True
        thread.join(10)
    assert not thread.is_alive()


def test_autosaver_writes_the_recovery_file_on_the_worker(device, tmp_path):
    session = Session(device, tmp_path / "work", tmp_path / "home", seed=1)
    app = create_app(session, None, mads_per_sec=1e15)
    saver = Autosaver(session, app.state.worker, interval=0.05)
    saver.start()
    try:
        app.state.worker.submit(lambda: session.apply({"op": "add_cppn"}), command=True).result(30)
        recovery = tmp_path / "home" / "recovery" / "recovery.cppn"
        deadline = time.time() + 30
        while not recovery.is_file() and time.time() < deadline:
            time.sleep(0.05)
        assert recovery.is_file()
    finally:
        saver.stop()
        app.state.worker.stop()
    assert not saver.is_alive()


def test_app_command_passes_its_options_to_the_launcher(monkeypatch):
    seen = {}
    monkeypatch.setattr(app_main, "run", lambda **kwargs: seen.update(kwargs))
    assert main(["app", "--no-window", "--port", "8765"]) == 0
    assert seen == {"browser": False, "window": False, "port": 8765, "project": None}
    assert main(["app", "--browser", "some.cppn"]) == 0
    assert seen == {"browser": True, "window": True, "port": None, "project": "some.cppn"}


def test_windowless_start_logs_to_a_file_and_reports_a_failed_start(monkeypatch, tmp_path):
    """Started from a shortcut there is no console: output goes to a log, and a failure is shown, not lost."""
    import sys

    monkeypatch.setenv("CPPN_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "argv", ["cppn-studio-app", "some.cppn"])
    seen, shown = {}, []

    def fake_run(**kwargs):
        seen.update(kwargs)
        print("engine output")
        raise RuntimeError("the GPU caught fire")

    monkeypatch.setattr(app_main, "run", fake_run)
    monkeypatch.setattr(app_main, "_show_error", shown.append)
    assert app_main.main_gui() == 1
    assert seen == {"project": "some.cppn"}
    assert len(shown) == 1 and "the GPU caught fire" in shown[0] and "app.log" in shown[0]
    sys.stdout.flush()
    log = (tmp_path / "app.log").read_text()
    assert "engine output" in log and "RuntimeError: the GPU caught fire" in log


def test_windowless_start_returns_zero_when_the_window_closes_normally(monkeypatch, tmp_path):
    import sys

    monkeypatch.setenv("CPPN_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["cppn-studio-app"])
    seen = {}
    monkeypatch.setattr(app_main, "run", lambda **kwargs: seen.update(kwargs))
    monkeypatch.setattr(app_main, "_show_error", lambda text: (_ for _ in ()).throw(AssertionError(text)))
    assert app_main.main_gui() == 0 and seen == {"project": None}
