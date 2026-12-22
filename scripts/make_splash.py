"""Draw the launch screen's background, src/cppn_studio/app/splash.jpg, from the first trained preset.

The picture is drawn once here and shipped, because the splash has to appear before PyTorch loads.

    .venv\\Scripts\\python.exe scripts/make_splash.py [--preset NAME]
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from PIL import Image

from cppn_studio.app.presets import _trained
from cppn_studio.device import get_device
from cppn_studio.mcp.studio import Studio

OUT = Path(__file__).resolve().parent.parent / "src" / "cppn_studio" / "app" / "splash.jpg"
WIDTH, HEIGHT = 960, 600  # twice the card (splash.SPLASH_SIZE), sharp on high-DPI screens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default=next(iter(_trained())))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        studio = Studio(get_device(), Path(work), seed=1)
        studio.call("new_project", {"width": WIDTH, "height": HEIGHT, "dpi": 72})
        layer = studio.session.doc.layers[-1].id
        studio.call("apply_preset", {"layer": layer, "name": args.preset})
        rgb = studio._draw(WIDTH)
    Image.fromarray(rgb).save(OUT, format="JPEG", quality=88, optimize=True)
    print(f"{args.preset} -> {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
