"""Make double-clicking a .cppn file open it in CPPN Studio (Windows).

The windowless launcher registers .cppn for the current user only (HKEY_CURRENT_USER, no admin
rights needed) each time it starts, and writes only when something changed, such as the app
having moved.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Protocol

PROG_ID = "CPPNStudio.Project"
ICON = Path(__file__).parent / "cppn-studio.ico"


class Registry(Protocol):
    def read(self, key: str) -> str | None: ...
    def write(self, key: str, value: str) -> None: ...


def entries(exe: Path, icon: Path) -> Iterable[tuple[str, str]]:
    """Each key under HKEY_CURRENT_USER and the default value it should hold."""
    classes = r"Software\Classes"
    yield rf"{classes}\.cppn", PROG_ID
    yield rf"{classes}\{PROG_ID}", "CPPN Studio project"
    yield rf"{classes}\{PROG_ID}\DefaultIcon", str(icon)
    yield rf"{classes}\{PROG_ID}\shell\open\command", f'"{exe}" "%1"'


def register(exe: Path, icon: Path, registry: Registry) -> bool:
    """Point .cppn files at `exe`; True if anything had to change."""
    changed = False
    for key, value in entries(exe, icon):
        if registry.read(key) != value:
            registry.write(key, value)
            changed = True
    return changed


def launcher(argv0: str, executable: str) -> Path:
    """The cppn-studio-app.exe to open files with: the one running, or the one beside Python."""
    running = Path(argv0)
    if running.name.lower() == "cppn-studio-app.exe":
        return running
    return Path(executable).parent / "cppn-studio-app.exe"


class WindowsRegistry:
    """The current user's part of the real registry."""

    def read(self, key: str) -> str | None:
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
                return winreg.QueryValue(k, None)
        except OSError:
            return None

    def write(self, key: str, value: str) -> None:
        import winreg

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key) as k:
            winreg.SetValue(k, "", winreg.REG_SZ, value)


def register_this_app() -> None:
    """Called by the windowless launcher at start. Never stops the app from starting."""
    if sys.platform != "win32":
        return
    try:
        exe = launcher(sys.argv[0], sys.executable).resolve()
        if not exe.is_file():
            return
        if register(exe, ICON, WindowsRegistry()):
            import ctypes

            ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)  # SHCNE_ASSOCCHANGED: Explorer looks again
    except Exception as e:  # a locked-down registry: double-clicks just won't work
        print(f"could not register .cppn files: {e}", file=sys.stderr)
