"""The fonts installed on this computer: found by scanning the font folders, each face named from its
own name table, so families group as they do in other apps' font menus.

A scan reads every font file once; what it learnt is kept in the app's home folder, keyed by each
file's size and time, so later scans only open new or changed files.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

FONT_SUFFIXES = (".ttf", ".otf", ".ttc", ".otc")
# when a layer's font is not installed: the first of these that is
FALLBACK_FAMILIES = ("Arial", "Segoe UI", "Helvetica", "DejaVu Sans", "Liberation Sans", "Noto Sans")
_CACHE_VERSION = 1


@dataclass(frozen=True)
class FontFace:
    id: str
    path: str
    index: int  # the face's place in a collection (.ttc); 0 otherwise
    family: str
    style: str
    weight: int = 400
    italic: bool = False

    def as_dict(self) -> dict:
        return {"id": self.id, "family": self.family, "style": self.style, "weight": self.weight, "italic": self.italic}


def face_id(path: str, index: int) -> str:
    return hashlib.sha1(f"{os.path.normcase(path)}#{index}".encode()).hexdigest()[:12]


def system_font_dirs() -> list[Path]:
    if sys.platform == "win32":
        dirs = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"]
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
        return dirs
    if sys.platform == "darwin":
        return [Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library" / "Fonts"]
    return [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".local" / "share" / "fonts", Path.home() / ".fonts"]


def read_faces(path: Path) -> list[dict]:
    """The faces in one font file, named from their name tables: [] when it is not a font fontTools reads."""
    from fontTools.ttLib import TTCollection, TTFont

    faces = []
    try:
        if path.suffix.lower() in (".ttc", ".otc"):
            fonts = TTCollection(str(path), lazy=True).fonts
        else:
            fonts = [TTFont(str(path), lazy=True)]
        for index, font in enumerate(fonts):
            if "name" not in font or "cmap" not in font or "hmtx" not in font:
                continue
            name = font["name"]
            family = name.getBestFamilyName()
            style = name.getBestSubFamilyName() or "Regular"
            if not family:
                continue
            os2 = font["OS/2"] if "OS/2" in font else None
            weight = int(getattr(os2, "usWeightClass", 400) or 400)
            italic = bool(os2 is not None and os2.fsSelection & 1) or "italic" in style.lower() or "oblique" in style.lower()
            faces.append({"index": index, "family": str(family), "style": str(style), "weight": weight, "italic": italic})
    except Exception:  # a broken or unusual file: leave it out
        return []
    return faces


class FontIndex:
    """The faces in some folders. Scanned on first use (or `scan()`), safe to share between threads."""

    def __init__(self, dirs: list[Path], cache: Path | None = None):
        self.dirs = [Path(d) for d in dirs]
        self.cache = cache
        self._faces: list[FontFace] | None = None
        self._lock = threading.Lock()

    def scan(self) -> list[FontFace]:
        with self._lock:
            if self._faces is None:
                self._faces = self._scan()
            return self._faces

    @property
    def scanned(self) -> bool:
        return self._faces is not None

    def _scan(self) -> list[FontFace]:
        known = self._read_cache()
        seen: dict[str, dict] = {}
        for folder in self.dirs:
            if not folder.is_dir():
                continue
            for path in sorted(folder.rglob("*")):
                if path.suffix.lower() not in FONT_SUFFIXES or not path.is_file():
                    continue
                try:
                    st = path.stat()
                except OSError:
                    continue
                key = str(path)
                stamp = [st.st_size, int(st.st_mtime)]
                entry = known.get(key)
                if entry is None or entry.get("stamp") != stamp:
                    entry = {"stamp": stamp, "faces": read_faces(path)}
                seen[key] = entry
        self._write_cache(seen)
        faces = []
        taken: set[tuple[str, str]] = set()
        for path, entry in seen.items():
            for f in entry["faces"]:
                name = (f["family"].lower(), f["style"].lower())
                if name in taken:  # the same face installed twice: the first found wins
                    continue
                taken.add(name)
                faces.append(FontFace(id=face_id(path, f["index"]), path=path, **f))
        faces.sort(key=lambda f: (f.family.lower(), f.italic, f.weight, f.style.lower()))
        return faces

    def _read_cache(self) -> dict:
        if self.cache is None or not self.cache.exists():
            return {}
        try:
            data = json.loads(self.cache.read_text(encoding="utf-8"))
            return data["files"] if data.get("version") == _CACHE_VERSION else {}
        except (OSError, ValueError, KeyError, TypeError):
            return {}

    def _write_cache(self, files: dict) -> None:
        if self.cache is None:
            return
        try:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            self.cache.write_text(json.dumps({"version": _CACHE_VERSION, "files": files}), encoding="utf-8")
        except OSError:
            pass

    def faces(self) -> list[FontFace]:
        return list(self.scan())

    def by_id(self, face: str) -> FontFace | None:
        return next((f for f in self.scan() if f.id == face), None)

    def resolve(self, family: str, style: str) -> tuple[FontFace | None, bool]:
        """The face to draw `family` `style` with, and whether it is that face. A missing style
        falls back to the family's regular face, a missing family to a common sans serif."""
        faces = self.scan()
        fam = [f for f in faces if f.family.lower() == family.lower()]
        exact = next((f for f in fam if f.style.lower() == style.lower()), None)
        if exact is not None:
            return exact, True
        if fam:
            return _regular(fam), False
        for name in FALLBACK_FAMILIES:
            fam = [f for f in faces if f.family.lower() == name.lower()]
            if fam:
                return _regular(fam), False
        return (faces[0] if faces else None), False


def _regular(faces: list[FontFace]) -> FontFace:
    return min(faces, key=lambda f: (f.italic, abs(f.weight - 400), f.style.lower() != "regular"))


_default: FontIndex | None = None
_default_lock = threading.Lock()


def default_index() -> FontIndex:
    """The fonts installed on this computer."""
    global _default
    with _default_lock:
        if _default is None:
            from ..home import app_home

            _default = FontIndex(system_font_dirs(), app_home() / "fonts.json")
        return _default


def set_default_index(index: FontIndex | None) -> None:
    """Use other folders' fonts (tests); None goes back to the installed ones."""
    global _default
    with _default_lock:
        _default = index


def font_list(index: FontIndex | None = None) -> list[dict]:
    return [f.as_dict() for f in (index or default_index()).faces()]


__all__ = ["FontFace", "FontIndex", "default_index", "set_default_index", "font_list", "system_font_dirs", "read_faces"]
