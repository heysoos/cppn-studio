"""The Windows taskbar shows the app as itself, with its own icon, not as the Python launcher."""

import ctypes
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows taskbar only")


def test_process_gets_the_app_id():
    from cppn_studio.app import taskbar

    taskbar.set_process_app_id()

    assert taskbar.process_app_id() == taskbar.APP_ID


def test_window_carries_id_icon_and_relaunch_command(tmp_path):
    from cppn_studio.app import taskbar

    user32 = ctypes.windll.user32
    user32.CreateWindowExW.restype = ctypes.c_void_p
    user32.CreateWindowExW.argtypes = [ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    user32.DestroyWindow.argtypes = [ctypes.c_void_p]
    hwnd = user32.CreateWindowExW(0, "STATIC", "test", 0, 0, 0, 10, 10, None, None, None, None)
    assert hwnd
    try:
        icon = tmp_path / "app.ico"
        taskbar.set_window_identity(hwnd, icon, '"C:\\app.exe"', "CPPN Studio")

        props = taskbar.window_properties(hwnd)
        assert props == {
            "id": taskbar.APP_ID,
            "relaunch_command": '"C:\\app.exe"',
            "relaunch_icon": f"{icon},0",
            "relaunch_name": "CPPN Studio",
        }
    finally:
        user32.DestroyWindow(hwnd)
