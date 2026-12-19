"""Packs a release zip: the project's files as git tracks them, plus the built UI, so that
installing needs no Node.js.

    cd frontend; npm ci; npm run build; cd ..
    python scripts/make_release.py            -> dist/cppn-studio-<version>.zip
    python scripts/make_release.py --check-tag v0.2.0   fails unless the tag is this version
    python scripts/make_release.py --notes    -> this version's CHANGELOG.md section
"""

from __future__ import annotations

import re
import subprocess
import sys
import zipfile
from pathlib import Path

STATIC = Path("src/cppn_studio/app/static")


def _version(root: Path) -> str:
    text = (root / "src" / "cppn_studio" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__ = "([^"]+)"', text).group(1)


def check_tag(root: Path, tag: str) -> None:
    if tag != f"v{_version(root)}":
        raise SystemExit(f"tag {tag} is not v{_version(root)}: bump the version (docs/releasing.md) before tagging")


def release_notes(root: Path, version: str) -> str:
    """The text under `## <version>` in CHANGELOG.md, up to the next `## ` heading."""
    text = (Path(root) / "CHANGELOG.md").read_text(encoding="utf-8")
    match = re.search(rf"^## {re.escape(version)}\b[^\n]*\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    if not match:
        raise SystemExit(f"CHANGELOG.md has no section for {version}")
    return match.group(1).strip()


def make_release(root: Path, static: Path, out_dir: Path) -> Path:
    root, static, out_dir = Path(root), Path(static), Path(out_dir)
    if not (static / "index.html").is_file():
        raise SystemExit(f"{static} has no built UI. Run `npm ci` and `npm run build` in frontend first.")
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout.decode().split("\0")
    top = f"cppn-studio-{_version(root)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{top}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in tracked:
            if name and (root / name).is_file():
                z.write(root / name, f"{top}/{name}")
        for path in sorted(static.rglob("*")):
            if path.is_file() and path.suffix != ".map":
                z.write(path, f"{top}/{STATIC.as_posix()}/{path.relative_to(static).as_posix()}")
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    if sys.argv[1:2] == ["--check-tag"]:
        check_tag(root, sys.argv[2])
    elif sys.argv[1:] == ["--notes"]:
        print(release_notes(root, _version(root)))
    else:
        print(make_release(root, root / STATIC, root / "dist"))
