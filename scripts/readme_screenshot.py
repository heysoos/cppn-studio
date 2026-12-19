"""Remakes docs/images/app.png: a two-layer demo with effects, the weights drawer open and the
Effects tab showing, at 1500 x 950. Runs on the CPU in a throwaway folder; needs the built UI and
Playwright's Chromium (`npx playwright install chromium`).

    .venv/Scripts/python.exe scripts/readme_screenshot.py
"""

from __future__ import annotations

import asyncio
import base64
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]
PORT, DEBUG = 8779, 9339
CLICK = """(t => { const els = [...document.querySelectorAll("button,[role=tab],div,span")]
  .filter(e => e.textContent.trim() === t || (e.textContent.trim().startsWith(t) && e.children.length < 4));
  const e = els[els.length - 1]; if (!e) return "missing " + t;
  e.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true })); e.click(); return t; })"""
FIT = """(() => { for (const t of [window, document]) t.dispatchEvent(new KeyboardEvent("keydown",
  { key: "0", code: "Digit0", ctrlKey: true, bubbles: true })); return "fit"; })()"""
STEPS = [f"{CLICK}('Metal Flower')", f"{CLICK}('Show weights')", f"{CLICK}('Effects')", FIT]


def make_project(folder: Path) -> Path:
    from cppn_studio.mcp.studio import Studio

    st = Studio("cpu", folder / "work", seed=7)
    st.call("new_project", {"width": 3000, "height": 2000, "dpi": 300})
    base = st.session.doc.layers[0].id
    st.call("apply_preset", {"layer": base, "name": "Metal Flower"})
    st.call("apply", {"commands": [
        {"op": "set_layer", "id": base, "props": {"name": "Metal Flower"}},
        {"op": "add_cppn", "id": "top", "seed": 3},
        {"op": "set_layer", "id": "top", "props": {"name": "Film Noir", "blend": "multiply", "opacity": 0.6}},
        {"op": "add_effect", "id": base, "kind": "twirl"},
        {"op": "add_effect", "id": "top", "kind": "mirror"},
        {"op": "add_effect", "id": "top", "kind": "glow"},
    ]})
    st.call("apply_preset", {"layer": "top", "name": "Film Noir"})
    path = folder / "readme.cppn"
    st.call("save_project", {"path": str(path), "overwrite": True})
    return path


async def capture(out: Path, profile: Path) -> None:
    chrome = sorted(glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\ms-playwright\chromium-*\chrome-win64\chrome.exe")))[-1]
    browser = subprocess.Popen([chrome, "--headless=new", f"--remote-debugging-port={DEBUG}", f"--user-data-dir={profile}",
                                "--window-size=1500,950", "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "about:blank"])
    try:
        for _ in range(100):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{DEBUG}/json"))
                break
            except OSError:
                time.sleep(0.2)
        url = next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"]
        async with websockets.connect(url, max_size=50_000_000) as ws:
            ids = iter(range(1, 1_000_000))

            async def send(method, **params):
                my = next(ids)
                await ws.send(json.dumps({"id": my, "method": method, "params": params}))
                while (m := json.loads(await ws.recv())).get("id") != my:
                    pass
                return m

            await send("Emulation.setDeviceMetricsOverride", width=1500, height=950, deviceScaleFactor=1, mobile=False)
            await send("Page.navigate", url=f"http://127.0.0.1:{PORT}/")
            await asyncio.sleep(8)
            for js in STEPS:
                await send("Runtime.evaluate", expression=js)
                await asyncio.sleep(1.5)
            await asyncio.sleep(4)
            shot = await send("Page.captureScreenshot", format="png")
            out.write_bytes(base64.b64decode(shot["result"]["data"]))
    finally:
        browser.kill()
        browser.wait()


def main() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        project = make_project(folder)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "CPPN_STUDIO_HOME": str(folder / "home")}
        app = subprocess.Popen([sys.executable, "-m", "cppn_studio.cli", "app", "--no-window", "--port", str(PORT), str(project)], env=env)
        try:
            for _ in range(300):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/")
                    break
                except OSError:
                    time.sleep(0.2)
            asyncio.run(capture(ROOT / "docs" / "images" / "app.png", folder / "chrome"))
        finally:
            app.kill()
    print(ROOT / "docs" / "images" / "app.png")


if __name__ == "__main__":
    main()
