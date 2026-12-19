"""A "CPPN Studio" shortcut on the Desktop and in the Start menu (Windows) that opens the app
without a console window: `cppn-studio shortcut`.

The shortcut runs the windowless launcher (`cppn-studio-app`, a gui-script) that installing the
package puts beside the Python it runs on. Windows makes .lnk files through its WScript.Shell
object, reached here from PowerShell.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Callable, Iterable

from .fileassoc import ICON

NAME = "CPPN Studio.lnk"


class ShortcutError(ValueError):
    pass


def launcher() -> Path:
    return Path(sys.executable).parent / "cppn-studio-app.exe"


def _quote(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def script(link: Path, target: Path, icon: Path) -> str:
    return "; ".join([
        "$s = New-Object -ComObject WScript.Shell",
        f"$l = $s.CreateShortcut({_quote(link)})",
        f"$l.TargetPath = {_quote(target)}",
        f"$l.WorkingDirectory = {_quote(Path.home())}",
        f"$l.IconLocation = {_quote(icon)}",
        "$l.Description = 'Layered CPPN art'",
        "$l.Save()",
    ])


def _powershell(text: str) -> None:
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", text], check=True, capture_output=True)


def make(folders: Iterable[Path], exe: Path, run: Callable[[str], None] = _powershell) -> list[Path]:
    if not exe.is_file():
        raise ShortcutError(f"{exe} is missing: reinstall CPPN Studio so it has its cppn-studio-app launcher")
    made = []
    for folder in folders:
        link = Path(folder) / NAME
        run(script(link, exe, ICON))
        made.append(link)
    return made


def folders(desktop: bool, start_menu: bool) -> list[Path]:
    """The Desktop and/or the Start menu's Programs folder; both when neither is asked for."""
    if not desktop and not start_menu:
        desktop = start_menu = True
    out = []
    if desktop:
        out.append(Path(_special("Desktop")))
    if start_menu:
        out.append(Path(_special("Programs")))
    return out


def _special(name: str) -> str:
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                           f"[Environment]::GetFolderPath('{name}')"], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def command(desktop: bool, start_menu: bool) -> list[Path]:
    if sys.platform != "win32":
        raise ShortcutError("shortcut is for Windows; elsewhere run `cppn-studio app`")
    return make(folders(desktop, start_menu), launcher())
