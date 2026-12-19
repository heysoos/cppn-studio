"""Make Windows show the app on the taskbar as itself.

Without this, Windows files the window under the launcher (`cppn-studio-app.exe`, which carries
Python's icon), so the taskbar button and any pin show Python. An app ID of its own gives the
window its own taskbar button with the window's icon; the relaunch properties tell Windows what to
start, and with which icon and name, when that button is pinned."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path

APP_ID = "Heysoos.CPPNStudio"

_VT_LPWSTR = 31


class _GUID(ctypes.Structure):
    _fields_ = [("d1", ctypes.c_uint32), ("d2", ctypes.c_uint16), ("d3", ctypes.c_uint16), ("d4", ctypes.c_ubyte * 8)]

    @classmethod
    def parse(cls, text: str) -> "_GUID":
        a, b, c, d, e = text.strip("{}").split("-")
        tail = bytes.fromhex(d + e)
        return cls(int(a, 16), int(b, 16), int(c, 16), (ctypes.c_ubyte * 8)(*tail))


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", _GUID), ("pid", ctypes.c_uint32)]


class _PROPVARIANT(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort), ("r3", ctypes.c_ushort),
                ("value", ctypes.c_void_p), ("pad", ctypes.c_void_p)]


_APP_MODEL = "{9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}"
_KEYS = {"id": 5, "relaunch_command": 2, "relaunch_icon": 3, "relaunch_name": 4}
_IID_IPROPERTYSTORE = "{886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99}"


def _key(pid: int) -> _PROPERTYKEY:
    return _PROPERTYKEY(_GUID.parse(_APP_MODEL), pid)


def set_process_app_id() -> None:
    """Call before any window opens."""
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(ctypes.c_wchar_p(APP_ID))


def process_app_id() -> str | None:
    out = ctypes.c_wchar_p()
    if ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID(ctypes.byref(out)) != 0:
        return None
    value = out.value
    ctypes.windll.ole32.CoTaskMemFree(out)
    return value


class _Store:
    """The window's IPropertyStore, called through its vtable."""

    def __init__(self, hwnd: int):
        ctypes.windll.ole32.CoInitialize(None)
        self.ptr = ctypes.c_void_p()
        shell32 = ctypes.windll.shell32
        shell32.SHGetPropertyStoreForWindow.argtypes = [wintypes.HWND, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        iid = _GUID.parse(_IID_IPROPERTYSTORE)
        hr = shell32.SHGetPropertyStoreForWindow(hwnd, ctypes.byref(iid), ctypes.byref(self.ptr))
        if hr != 0:
            raise OSError(f"SHGetPropertyStoreForWindow failed: {hr:#x}")

    def _method(self, index: int, *argtypes):
        vtable = ctypes.cast(self.ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtable[index])

    def get(self, pid: int) -> str | None:
        pv = _PROPVARIANT()
        key = _key(pid)
        self._method(5, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT))(self.ptr, ctypes.byref(key), ctypes.byref(pv))
        value = ctypes.wstring_at(pv.value) if pv.vt == _VT_LPWSTR and pv.value else None
        ctypes.windll.ole32.PropVariantClear(ctypes.byref(pv))
        return value

    def set(self, pid: int, text: str) -> None:
        buf = ctypes.create_unicode_buffer(text)
        pv = _PROPVARIANT(vt=_VT_LPWSTR, value=ctypes.cast(buf, ctypes.c_void_p))
        key = _key(pid)
        hr = self._method(6, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT))(self.ptr, ctypes.byref(key), ctypes.byref(pv))
        if hr != 0:
            raise OSError(f"IPropertyStore.SetValue failed: {hr:#x}")

    def close(self) -> None:
        self._method(7)(self.ptr)  # Commit
        self._method(2)(self.ptr)  # Release


def set_window_identity(hwnd: int, icon: Path, relaunch_command: str, name: str) -> None:
    store = _Store(hwnd)
    try:
        # Windows reads the relaunch command and name only together, and only beside an ID.
        store.set(_KEYS["relaunch_command"], relaunch_command)
        store.set(_KEYS["relaunch_icon"], f"{icon},0")
        store.set(_KEYS["relaunch_name"], name)
        store.set(_KEYS["id"], APP_ID)
    finally:
        store.close()


def window_properties(hwnd: int) -> dict[str, str | None]:
    store = _Store(hwnd)
    try:
        return {name: store.get(pid) for name, pid in _KEYS.items()}
    finally:
        store.close()
