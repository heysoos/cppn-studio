"""The launch screen: shown before PyTorch loads, and it says what the engine is doing."""

import json
import subprocess
import sys

import cppn_studio.app.main as app_main
from cppn_studio.app.splash import SPLASH_IMAGE, Splash, splash_html


def test_the_launcher_module_loads_without_pytorch():
    """The splash can only appear quickly if the launcher imports nothing heavy before showing it."""
    for module in ("cppn_studio.app.main", "cppn_studio.cli"):  # the shortcut's launcher, and `cppn-studio app`
        code = f"import sys, {module}; print('torch' in sys.modules, 'uvicorn' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
        assert out == ["False", "False"], module


def test_splash_page_carries_its_picture_and_a_status_line():
    assert SPLASH_IMAGE.is_file()
    html = splash_html("0.9.9")
    assert "data:image/jpeg;base64," in html
    assert 'id="status"' in html and "0.9.9" in html
    assert "http" not in html.replace("http-equiv", "")  # nothing to fetch: the server is not up yet


class FakeWindow:
    def __init__(self):
        self.calls = []

    def evaluate_js(self, code):
        self.calls.append(code)


def test_splash_steps_report_text_and_progress_in_order():
    window = FakeWindow()
    splash = Splash(window, total=4)
    splash.step('Opening "rose\'s".cppn')
    splash.step("Starting the engine")
    assert len(window.calls) == 2
    first = window.calls[0]
    assert first.startswith("setStatus(") and json.dumps('Opening "rose\'s".cppn') in first
    assert "0.25" in first and "0.5" in window.calls[1]


def test_a_closed_splash_does_not_stop_the_start():
    class Gone:
        def evaluate_js(self, code):
            raise RuntimeError("window is gone")

    Splash(Gone(), total=2).step("Loading PyTorch")  # no exception


def test_engine_start_reports_each_stage(device, tmp_path, monkeypatch):
    monkeypatch.setenv("CPPN_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(app_main, "get_device", lambda: device, raising=False)
    seen = []
    engine = app_main.start_engine(report=seen.append, device=device)
    try:
        assert seen == list(app_main.STAGES[: len(seen)])
        assert seen[0] == "Loading PyTorch" and seen[-1] == "Starting the engine"
        assert engine.url.startswith("http://127.0.0.1:")
    finally:
        engine.stop()
    assert not engine.thread.is_alive()


class FakeEvent:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def fire(self):
        for handler in self.handlers:
            handler()


class FakeWebviewWindow(FakeWindow):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs, self.destroyed, self.shown = kwargs, False, False
        self.events = type("Events", (), {})()
        for name in ("closing", "shown", "loaded"):
            setattr(self.events, name, FakeEvent())

    def destroy(self):
        self.destroyed = True

    def show(self):
        self.shown = True


def test_the_splash_is_a_small_card_and_the_main_window_opens_when_ready(monkeypatch):
    """Like any program's launch screen: a small borderless card, not a window-sized picture."""
    import types

    windows = []
    fake = types.ModuleType("webview")
    fake.create_window = lambda title, **kwargs: windows.append(FakeWebviewWindow(**kwargs)) or windows[-1]

    def start(func=None, *args, **kwargs):
        func()
        windows[-1].events.loaded.fire()  # the interface has loaded in the main window

    fake.start = start
    fake.screens = [types.SimpleNamespace(x=0, y=0, width=1920, height=1080)]
    monkeypatch.setitem(sys.modules, "webview", fake)

    class FakeEngine:
        url = "http://127.0.0.1:1"
        session = types.SimpleNamespace(dirty=False, end=lambda: None)
        stopped = False

        def stop(self):
            FakeEngine.stopped = True

    def fake_start_engine(port, project, report):
        for stage in app_main.STAGES:
            report(stage)
        return FakeEngine()

    monkeypatch.setattr(app_main, "start_engine", fake_start_engine)
    app_main._run_window(None, None)

    splash, main = windows
    assert splash.kwargs["frameless"] and splash.kwargs["width"] <= 520 and splash.kwargs["height"] <= 340
    assert "html" in splash.kwargs and len(splash.calls) == len(app_main.STAGES) + 1
    w, h = splash.kwargs["width"], splash.kwargs["height"]
    assert (splash.kwargs["x"], splash.kwargs["y"]) == ((1920 - w) // 2, (1080 - h) // 2)  # centred
    assert main.kwargs["url"] == FakeEngine.url and main.kwargs["hidden"]
    assert main.shown and splash.destroyed and FakeEngine.stopped
