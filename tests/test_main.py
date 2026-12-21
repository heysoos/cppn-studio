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
    assert seen == {"browser": False, "window": False, "port": 8765, "project": None, "idle_exit": None, "max_minutes": None}
    assert main(["app", "--browser", "some.cppn"]) == 0
    assert seen == {"browser": True, "window": True, "port": None, "project": "some.cppn", "idle_exit": None, "max_minutes": None}
    assert main(["app", "--no-window", "--idle-exit", "60", "--max-minutes", "90"]) == 0
    assert seen["idle_exit"] == 60 and seen["max_minutes"] == 90


def test_lifetime_ends_after_idle_time_without_a_client():
    life = app_main.Lifetime(idle_exit=10, max_minutes=None, now=100.0)
    assert not life.over(105.0, clients=0)
    assert not life.over(108.0, clients=1)  # a client resets the idle clock
    assert not life.over(117.0, clients=0)
    assert life.over(118.5, clients=0)


def test_lifetime_ends_at_the_hard_limit_even_with_a_client():
    life = app_main.Lifetime(idle_exit=None, max_minutes=1, now=0.0)
    assert not life.over(59.0, clients=1)
    assert life.over(60.0, clients=1)


def test_lifetime_without_limits_never_ends():
    life = app_main.Lifetime(idle_exit=None, max_minutes=None, now=0.0)
    assert not life.over(1e9, clients=0)


def test_windowless_engine_exits_by_itself_when_idle(monkeypatch, tmp_path):
    import threading

    monkeypatch.setenv("CPPN_STUDIO_HOME", str(tmp_path / "home"))
    done = threading.Event()

    def go():
        app_main.run(window=False, port=free_port(), idle_exit=1)
        done.set()

    threading.Thread(target=go, daemon=True).start()
    assert done.wait(60), "the engine kept running with no client"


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
