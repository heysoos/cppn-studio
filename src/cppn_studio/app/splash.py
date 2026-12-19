"""The launch screen: a small card with a picture from the first preset and a line saying what is loading.

It is shown before PyTorch loads, so this module imports nothing heavy and the page fetches
nothing (the engine's server is not up yet). The picture is made by scripts/make_splash.py.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

SPLASH_IMAGE = Path(__file__).parent / "splash.jpg"
BACKGROUND = "#1b1b1b"  # the Darkroom well, so the window never flashes white
SPLASH_SIZE = (480, 300)  # a small card in the middle of the screen, like any launch screen

_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>CPPN Studio</title><style>
html, body { margin: 0; height: 100%; overflow: hidden; background: __BG__; cursor: default; user-select: none; }
.art { position: fixed; inset: 0; background: url("__IMG__") center / cover; animation: drift 20s ease-out both, show .4s ease-out both; }
.shade { position: fixed; inset: 0; background: linear-gradient(to top, rgba(0,0,0,.6), rgba(0,0,0,0) 55%); box-shadow: inset 0 0 0 1px rgba(255,255,255,.08); }
.text { position: fixed; left: 22px; bottom: 20px; color: #fff; font-family: "Segoe UI", system-ui, sans-serif;
        text-shadow: 0 1px 12px rgba(0,0,0,.35); }
h1 { margin: 0; font-weight: 400; font-size: 20px; letter-spacing: .02em; }
h1 span { font-size: 11px; opacity: .55; margin-left: 10px; letter-spacing: .04em; }
#status { margin: 4px 0 0; font-size: 12px; opacity: .8; min-height: 1.3em; transition: opacity .25s; }
.bar { position: fixed; left: 0; right: 0; bottom: 0; height: 2px; background: rgba(255,255,255,.12); }
.bar i { display: block; height: 100%; width: 0; background: rgba(255,255,255,.85); transition: width 1.6s cubic-bezier(.2,.7,.2,1); }
@keyframes drift { from { transform: scale(1.08); } to { transform: scale(1); } }
@keyframes show { from { opacity: 0; } to { opacity: 1; } }
</style></head><body>
<div class="art"></div><div class="shade"></div>
<div class="text"><h1>CPPN Studio<span>__VERSION__</span></h1><p id="status">Starting</p></div>
<div class="bar"><i id="fill"></i></div>
<script>
function setStatus(text, done) {
  document.getElementById("status").textContent = text;
  document.getElementById("fill").style.width = Math.round(done * 100) + "%";
}
</script>
</body></html>"""


def splash_html(version: str) -> str:
    image = base64.b64encode(SPLASH_IMAGE.read_bytes()).decode("ascii") if SPLASH_IMAGE.is_file() else ""
    return (
        _PAGE.replace("__BG__", BACKGROUND)
        .replace("__IMG__", f"data:image/jpeg;base64,{image}")
        .replace("__VERSION__", version)
    )


class Splash:
    """Says each stage on the launch screen; stage n of `total` fills the bar to n/total."""

    def __init__(self, window, total: int):
        self._window, self._total, self._done = window, max(1, total), 0

    def step(self, text: str) -> None:
        self._done += 1
        try:
            self._window.evaluate_js(f"setStatus({json.dumps(text)}, {min(1.0, self._done / self._total)})")
        except Exception:  # the user closed the window early; the start goes on and then stops
            pass
