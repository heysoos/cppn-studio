"""Start the engine and show the UI: `cppn-studio app`.

The window opens first, on the launch screen (splash.py), and the engine starts behind it. So this
module imports nothing heavy at the top: PyTorch and the server load inside `start_engine`."""

from __future__ import annotations

import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .. import __version__
from ..home import app_home
from .splash import BACKGROUND, SPLASH_SIZE, Splash, splash_html

if TYPE_CHECKING:
    import uvicorn

    from .session import Session
    from .worker import Worker

STATIC_DIR = Path(__file__).parent / "static"
ICON = Path(__file__).parent / "cppn-studio.ico"
AUTOSAVE_SECONDS = 120.0


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(app, port: int) -> tuple[uvicorn.Server, threading.Thread]:
    """Serve `app` on 127.0.0.1 only, in a background thread; returns once it accepts connections."""
    import uvicorn

    # pictures go to a window on this computer: compressing them takes far longer than sending them
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", ws_per_message_deflate=False))
    thread = threading.Thread(target=server.run, name="cppn-studio-server", daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started:
        if not thread.is_alive() or time.time() > deadline:
            raise RuntimeError(f"the engine could not start on port {port}")
        time.sleep(0.02)
    return server, thread


class Autosaver(threading.Thread):
    """Writes the recovery file every `interval` seconds, on the worker so it never races an edit."""

    def __init__(self, session: Session, worker: Worker, interval: float = AUTOSAVE_SECONDS, notify: Callable[[str], None] | None = None):
        super().__init__(name="cppn-studio-autosave", daemon=True)
        self._session, self._worker, self._interval, self._notify = session, worker, interval, notify
        self._halt = threading.Event()
        self._failing = False  # the last attempt failed and the windows have been told

    def run(self) -> None:
        while not self._halt.wait(self._interval):
            self.attempt()

    def attempt(self) -> None:
        """One autosave. A failure goes to the log every time, and to the windows once per streak:
        the next success re-arms it."""
        try:
            self._worker.submit(self._session.autosave, command=True).result()
        except Exception as e:  # autosave must never take the app down
            print(f"autosave failed: {e}")
            if self._notify is not None and not self._failing:
                self._notify(f"Autosave failed: {e or type(e).__name__}")
            self._failing = True
        else:
            self._failing = False

    def stop(self) -> None:
        self._halt.set()
        self.join(30)


def _relaunch_command() -> str:
    """What a pinned taskbar button starts: the windowless launcher beside this Python."""
    launcher = Path(sys.executable).parent / "cppn-studio-app.exe"
    return f'"{launcher}"' if launcher.is_file() else f'"{sys.executable}" -m cppn_studio.cli app'


# What the launch screen says, in order. Opening a project names it in place of the third.
STAGES = ("Loading PyTorch", "Finding the graphics card", "Preparing the canvas", "Starting the engine")
LAST_STAGE = "Opening the interface"


@dataclass
class Engine:
    session: Session
    app: object
    server: uvicorn.Server
    thread: threading.Thread
    saver: Autosaver
    workdir: Path

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.config.port}"

    def stop(self) -> None:
        self.saver.stop()
        self.server.should_exit = True
        self.thread.join(10)
        shutil.rmtree(self.workdir, ignore_errors=True)


def start_engine(
    port: int | None = None, project: str | None = None, report: Callable[[str], None] = lambda text: None, device=None
) -> Engine:
    """Load PyTorch, make the session and serve it; `report` hears each stage as it begins."""
    report(STAGES[0])
    from ..device import get_device
    from .server import create_app
    from .session import Session

    report(STAGES[1])
    device = device if device is not None else get_device()
    report(f"Opening {Path(project).name}" if project else STAGES[2])
    workdir = Path(tempfile.mkdtemp(prefix="cppn-studio-"))
    try:
        session = Session(device, workdir, app_home())
        if project:
            session.open(Path(project))
        report(STAGES[3])
        app = create_app(session, STATIC_DIR)
        server, thread = start_server(app, port or free_port())
    except BaseException:
        shutil.rmtree(workdir, ignore_errors=True)
        raise
    saver = Autosaver(session, app.state.worker, notify=app.state.engine.notify)
    saver.start()
    return Engine(session, app, server, thread, saver, workdir)


def _window_icon(window) -> None:
    """Windows shows Python's icon for the window and taskbar button unless the form is given ours."""
    try:
        from System import Action
        from System.Drawing import Icon

        from . import taskbar

        form = window.native

        def give_icon():
            form.Icon = Icon(str(ICON))
            taskbar.set_window_identity(form.Handle.ToInt64(), ICON, _relaunch_command(), "CPPN Studio")

        form.Invoke(Action(give_icon))
    except Exception as e:  # cosmetic only; other platforms have no WinForms form
        print(f"window icon not set: {e}", flush=True)


def _run_window(port: int | None, project: str | None) -> None:
    """A small launch card at once; the engine starts behind it; the main window shows when the UI has loaded."""
    import webview

    x = y = None
    try:  # centred on the main screen; pywebview would put it in the corner
        screen = webview.screens[0]
        x, y = screen.x + (screen.width - SPLASH_SIZE[0]) // 2, screen.y + (screen.height - SPLASH_SIZE[1]) // 2
    except Exception:
        pass
    card = webview.create_window(
        "CPPN Studio", html=splash_html(__version__), width=SPLASH_SIZE[0], height=SPLASH_SIZE[1], x=x, y=y,
        frameless=True, resizable=False, background_color=BACKGROUND,
    )  # fmt: skip
    started: dict = {}

    def open_main(url: str) -> None:
        window = webview.create_window(
            "CPPN Studio", url=url, width=1500, height=950, min_size=(900, 600), hidden=True, background_color=BACKGROUND
        )

        def loaded():
            window.show()
            card.destroy()

        def closing():
            if started["engine"].session.dirty:
                return window.create_confirmation_dialog("CPPN Studio", "Close without saving your changes?")
            return True

        window.events.loaded += loaded
        window.events.closing += closing
        if ICON.is_file() and sys.platform == "win32":
            window.events.shown += lambda: _window_icon(window)

    def boot():
        splash = Splash(card, total=len(STAGES) + 1)
        try:
            started["engine"] = start_engine(port, project, report=splash.step)
        except BaseException as e:
            started["error"] = e
            card.destroy()
            return
        splash.step(LAST_STAGE)
        open_main(started["engine"].url)

    if ICON.is_file() and sys.platform == "win32":
        from . import taskbar

        taskbar.set_process_app_id()  # before any window opens, so the app gets a taskbar button of its own
    try:
        webview.start(boot)
        if "engine" in started:
            started["engine"].session.end()  # the window closed normally, so the autosave is not needed
    finally:
        if "engine" in started:
            started["engine"].stop()
    if "error" in started:
        raise started["error"]


class Lifetime:
    """When a windowless engine should stop by itself: after `idle_exit` seconds with no client
    connected (counted from the start), or `max_minutes` after the start whatever is connected."""

    def __init__(self, idle_exit: float | None, max_minutes: float | None, now: float):
        self.idle_exit = idle_exit
        self.limit = None if max_minutes is None else now + max_minutes * 60
        self.last_client = now

    def over(self, now: float, clients: int) -> bool:
        if clients:
            self.last_client = now
        if self.limit is not None and now >= self.limit:
            return True
        return self.idle_exit is not None and not clients and now - self.last_client >= self.idle_exit


def run(
    browser: bool = False,
    window: bool = True,
    port: int | None = None,
    project: str | None = None,
    idle_exit: float | None = None,
    max_minutes: float | None = None,
) -> None:
    if window and not browser:
        from . import shortcut

        shortcut.first_launch(app_home())  # installing can't make a shortcut, so the first window does
        _run_window(port, project)
        return
    engine = start_engine(port, project, report=lambda text: print(f"{text} …", flush=True))
    try:
        print(f"CPPN Studio is running at {engine.url}  (Ctrl+C to stop)", flush=True)
        if browser:
            webbrowser.open(engine.url)
        life = Lifetime(idle_exit, max_minutes, time.monotonic())
        connections = engine.app.state.engine.connections
        while engine.thread.is_alive():
            engine.thread.join(0.5)
            if life.over(time.monotonic(), len(connections)):
                print("CPPN Studio stopped: idle or time limit reached", flush=True)
                break
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()


def _show_error(text: str) -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "CPPN Studio", 0x10)


def main_gui() -> int:
    """Entry point of the windowless `cppn-studio-app` launcher (shortcuts and double-clicks).

    There is no console, so output goes to app.log in the app's home folder and a failed start is
    shown in a message box instead of vanishing."""
    log_path = app_home() / "app.log"
    if sys.stdout is None or sys.stderr is None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(log_path, "w", encoding="utf-8", buffering=1)
    from .fileassoc import register_this_app

    register_this_app()  # double-clicking a .cppn file opens it here
    try:
        run(project=sys.argv[1] if len(sys.argv) > 1 else None)
    except Exception as e:
        traceback.print_exc()
        _show_error(f"CPPN Studio could not start: {e}\n\nDetails are in {log_path}")
        return 1
    return 0
