"""What we ship of other people's comes with its licence, and what we learned from them is credited."""

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LICENCES = "THIRD_PARTY_LICENSES.txt"

# Installed by npm with a library we use, but no part of the built UI.
NOT_IN_THE_UI = {"loose-envify", "js-tokens"}


def _licences() -> str:
    return (ROOT / LICENCES).read_text(encoding="utf-8")


def test_every_library_in_the_ui_has_its_licence():
    lock = json.loads((ROOT / "frontend" / "package-lock.json").read_text(encoding="utf-8"))["packages"]
    used = {
        path.rpartition("node_modules/")[2]
        for path, package in lock.items()
        if path and not any(package.get(k) for k in ("dev", "devOptional", "peer", "optional"))
    }
    assert {"react", "react-dom", "scheduler", "zustand"} <= used
    listed = _licences().replace(",", " ").split()
    assert [name for name in sorted(used - NOT_IN_THE_UI) if name not in listed] == []


def test_the_licence_texts_are_whole():
    text = _licences()
    for owner in ("The Evenlab authors", "Facebook, Inc.", "Paul Henschel", "The Archivo Project Authors", "Google LLC"):
        assert owner in text, owner
    assert text.count("Permission is hereby granted, free of charge") == 4  # Evenlab, React, Zustand, the font
    assert "SIL OPEN FONT LICENSE Version 1.1" in text and "Apache License" in text


def test_the_package_carries_the_licences():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license-files"] == ["LICENSE", LICENCES]


def test_the_readme_leads_to_the_credits():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    credits = (ROOT / "CREDITS.md").read_text(encoding="utf-8")
    assert "blob/main/CREDITS.md" in readme and f"blob/main/{LICENCES}" in readme
    assert "XorDev" in credits and LICENCES in credits
