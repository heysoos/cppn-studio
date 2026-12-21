"""Double-clicking a .cppn file opens it in CPPN Studio. Tests use a pretend registry, never the real one."""

import sys
from pathlib import Path

import pytest

from cppn_studio.app import fileassoc


class FakeRegistry:
    def __init__(self):
        self.values: dict[str, str] = {}
        self.writes = 0

    def read(self, key: str) -> str | None:
        return self.values.get(key)

    def write(self, key: str, value: str) -> None:
        self.values[key] = value
        self.writes += 1


def test_cppn_files_open_with_the_windowless_launcher():
    exe, icon = Path(r"C:\apps\cppn\.venv\Scripts\cppn-studio-app.exe"), Path(r"C:\apps\cppn\cppn-studio.ico")
    entries = dict(fileassoc.entries(exe, icon))
    assert entries[r"Software\Classes\.cppn"] == fileassoc.PROG_ID
    assert entries[rf"Software\Classes\{fileassoc.PROG_ID}\shell\open\command"] == f'"{exe}" "%1"'
    assert entries[rf"Software\Classes\{fileassoc.PROG_ID}\DefaultIcon"] == str(icon)
    assert all(key.startswith("Software\\Classes\\") for key in entries)  # this user only: no admin rights


def test_registering_writes_only_when_something_changed():
    registry, exe, icon = FakeRegistry(), Path(r"C:\a\cppn-studio-app.exe"), Path(r"C:\a\i.ico")
    assert fileassoc.register(exe, icon, registry) is True
    writes = registry.writes
    assert fileassoc.register(exe, icon, registry) is False and registry.writes == writes
    assert fileassoc.register(Path(r"C:\moved\cppn-studio-app.exe"), icon, registry) is True  # the app moved


@pytest.mark.skipif(sys.platform != "win32", reason="file association is Windows-only; the paths are Windows paths")
def test_the_launcher_is_found_beside_python():
    assert fileassoc.launcher(r"C:\a\Scripts\cppn-studio-app.exe", r"C:\a\Scripts\python.exe") == Path(r"C:\a\Scripts\cppn-studio-app.exe")
    # started some other way (python -m): the launcher in the same Scripts folder as python
    assert fileassoc.launcher(r"C:\src\main.py", r"C:\a\Scripts\pythonw.exe") == Path(r"C:\a\Scripts\cppn-studio-app.exe")
