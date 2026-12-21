"""Remakes the README's pictures from the projects in examples/: docs/images/app.png (screenshot.cppn,
the Network tab's inputs with the weights drawer open) and docs/images/training.png
(bicycle-kick.cppn, not in the repo: a trained layer with its Train tab). Runs on the CPU in a throwaway folder;
needs the built UI and Playwright's Chromium (`npx playwright install chromium`).

    .venv/Scripts/python.exe scripts/readme_screenshot.py [app|training]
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
from dataclasses import dataclass
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]
PORT, DEBUG = 8779, 9339


def click(selector: str) -> str:
    return f"""(() => {{ const e = document.querySelector({json.dumps(selector)}); if (!e) return "missing";
  e.dispatchEvent(new MouseEvent("pointerdown", {{ bubbles: true }})); e.click(); return "ok"; }})()"""


def click_text(selector: str, text: str) -> str:
    return f"""(() => {{ const e = [...document.querySelectorAll({json.dumps(selector)})].find(e => e.textContent.trim() === {json.dumps(text)});
  if (!e) return "missing"; e.dispatchEvent(new MouseEvent("pointerdown", {{ bubbles: true }})); e.click(); return "ok"; }})()"""


LAYERS_HEIGHT = """(() => {{ document.documentElement.style.setProperty("--layers-height", "{px}px"); return "layers {px}"; }})()"""
FIT = """(() => { for (const t of [window, document]) t.dispatchEvent(new KeyboardEvent("keydown",
  { key: "0", code: "Digit0", ctrlKey: true, bubbles: true })); return "fit"; })()"""


@dataclass
class Shot:
    project: str
    out: str
    size: tuple[int, int]
    steps: list[str]


SHOTS = {
    "app": Shot("screenshot.cppn", "app.png", (1500, 950), [
        click_text(".layer-row *", "Layer 1"),
        click_text(".tabs button", "Network"),
        click('[data-rail="Weights"]'),
        click_text("button", "Show weights"),
        click('[data-rail="Inputs"]'),
        LAYERS_HEIGHT.format(px=120),
        FIT,
    ]),
    "training": Shot("bicycle-kick.cppn", "training.png", (1500, 950), [
        click_text(".layer-row *", "Layer 15"),
        click_text(".tabs button", "Train"),
        FIT,
    ]),
}


async def capture(shot: Shot, out: Path, profile: Path) -> None:
    chrome = sorted(glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\ms-playwright\chromium-*\chrome-win64\chrome.exe")))[-1]
    w, h = shot.size
    browser = subprocess.Popen([chrome, "--headless=new", f"--remote-debugging-port={DEBUG}", f"--user-data-dir={profile}",
                                f"--window-size={w},{h}", "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "about:blank"])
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

            await send("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
            await send("Page.navigate", url=f"http://127.0.0.1:{PORT}/")
            await asyncio.sleep(10)
            for js in shot.steps:
                m = await send("Runtime.evaluate", expression=js)
                print(" ", m.get("result", {}).get("result", {}).get("value"))
                await asyncio.sleep(1.5)
            await asyncio.sleep(6)
            png = await send("Page.captureScreenshot", format="png")
            out.write_bytes(base64.b64decode(png["result"]["data"]))
    finally:
        browser.kill()
        browser.wait()


def take(shot: Shot) -> Path:
    out = ROOT / "docs" / "images" / shot.out
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "CPPN_STUDIO_HOME": str(folder / "home")}
        project = ROOT / "examples" / shot.project
        app = subprocess.Popen([sys.executable, "-m", "cppn_studio.cli", "app", "--no-window", "--port", str(PORT), "--idle-exit", "120", "--max-minutes", "10", str(project)], env=env)
        try:
            for _ in range(300):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/")
                    break
                except OSError:
                    time.sleep(0.2)
            asyncio.run(capture(shot, out, folder / "chrome"))
        finally:
            app.kill()
            app.wait()
    return out


def main() -> None:
    for name in sys.argv[1:] or list(SHOTS):
        print(name)
        print(take(SHOTS[name]))


if __name__ == "__main__":
    main()
