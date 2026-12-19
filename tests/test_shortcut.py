"""`cppn-studio shortcut`: a Desktop and Start menu entry that opens the app without a console."""

from pathlib import Path

import pytest

from cppn_studio.app import shortcut
from cppn_studio.cli import main


def test_the_launcher_sits_beside_the_python_running_the_app(monkeypatch, tmp_path):
    monkeypatch.setattr(shortcut.sys, "executable", str(tmp_path / "Scripts" / "python.exe"))
    assert shortcut.launcher() == tmp_path / "Scripts" / "cppn-studio-app.exe"


def test_the_script_names_the_link_target_and_icon():
    script = shortcut.script(Path("C:/Users/a/Desktop/CPPN Studio.lnk"), Path("C:/x/cppn-studio-app.exe"), Path("C:/x/i.ico"))
    assert "WScript.Shell" in script
    assert "'C:\\Users\\a\\Desktop\\CPPN Studio.lnk'" in script or "'C:/Users/a/Desktop/CPPN Studio.lnk'" in script
    assert "cppn-studio-app.exe" in script and "i.ico" in script


def test_a_quote_in_a_path_cannot_break_out_of_the_script():
    script = shortcut.script(Path("C:/O'Brien/CPPN Studio.lnk"), Path("C:/x/a.exe"), Path("C:/x/i.ico"))
    assert "O''Brien" in script


def test_make_writes_one_link_per_folder(tmp_path):
    exe = tmp_path / "cppn-studio-app.exe"
    exe.write_bytes(b"")
    ran = []
    made = shortcut.make([tmp_path / "Desktop", tmp_path / "Programs"], exe, run=ran.append)
    assert made == [tmp_path / "Desktop" / "CPPN Studio.lnk", tmp_path / "Programs" / "CPPN Studio.lnk"]
    assert len(ran) == 2


def test_make_refuses_without_the_launcher(tmp_path):
    with pytest.raises(shortcut.ShortcutError, match="cppn-studio-app"):
        shortcut.make([tmp_path], tmp_path / "missing.exe", run=lambda s: None)


def test_the_command_says_it_is_windows_only_elsewhere(monkeypatch, capsys):
    monkeypatch.setattr(shortcut.sys, "platform", "linux")
    assert main(["shortcut"]) == 2
    assert "Windows" in capsys.readouterr().err
