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


def test_first_launch_makes_the_shortcuts_once(tmp_path):
    made = []
    assert shortcut.first_launch(tmp_path, make_links=lambda: made.append(1), platform="win32") is True
    assert shortcut.first_launch(tmp_path, make_links=lambda: made.append(1), platform="win32") is False
    assert made == [1]


def test_a_deleted_shortcut_is_not_brought_back(tmp_path):
    shortcut.first_launch(tmp_path, make_links=lambda: None, platform="win32")
    assert (tmp_path / shortcut.MADE).is_file()


def test_first_launch_makes_nothing_off_windows(tmp_path):
    assert shortcut.first_launch(tmp_path, make_links=lambda: pytest.fail("made"), platform="linux") is False


def test_a_failed_first_launch_shortcut_never_stops_the_app_and_tries_again(tmp_path, capsys):
    def broken():
        raise OSError("no desktop")

    assert shortcut.first_launch(tmp_path, make_links=broken, platform="win32") is False
    assert "no desktop" in capsys.readouterr().err
    assert not (tmp_path / shortcut.MADE).exists()


def test_opening_the_window_tries_the_first_launch_shortcut(monkeypatch):
    from cppn_studio.app import main as app_main

    calls = []
    monkeypatch.setattr(app_main, "_run_window", lambda port, project: None)
    monkeypatch.setattr(shortcut, "first_launch", lambda home: calls.append(home))
    app_main.run(window=True)
    assert len(calls) == 1
