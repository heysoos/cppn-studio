"""List (and with --kill, stop) processes that dev work on CPPN Studio leaves behind.

    python scripts/leftovers.py                 list them; exit code 1 if any
    python scripts/leftovers.py --port 8771     only the engine on that port (and its parents)
    python scripts/leftovers.py --kill          stop what is listed, then check again

Found: windowless engines (`cppn_studio.cli app --no-window` / `--browser`), headless Playwright
Chromium, and test runs (pytest, vitest) older than --older minutes. Never touched: the native app
(cppn-studio-app), MCP servers (`cppn-studio mcp`, owned by Claude sessions), the user's own browser.
Windows only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

QUERY = (
    "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,"
    "@{n='Started';e={$_.CreationDate.ToUniversalTime().ToString('o')}},CommandLine | ConvertTo-Json -Compress"
)


def processes() -> list[dict]:
    out = subprocess.run(["powershell", "-NoProfile", "-Command", QUERY], capture_output=True, text=True, check=True).stdout
    return parse(out)


def parse(out: str) -> list[dict]:
    rows = json.loads(out or "[]", strict=False)  # PowerShell leaves control characters in command lines as they are
    return [r for r in (rows if isinstance(rows, list) else [rows]) if r.get("CommandLine")]


def kind(cmd: str) -> str | None:
    c = cmd.lower()
    exe = c[1:].split('"')[0] if c.startswith('"') else c.split(" ")[0]
    if exe.endswith(("bash.exe", "sh.exe", "cmd.exe", "powershell.exe", "pwsh.exe")):
        return None  # a shell that started one of these: stopping the process itself is enough
    if "cppn-studio-app" in c or re.search(r"cppn-studio(\.exe)?\"?\s+mcp\b", c):
        return None
    if re.search(r"cppn_studio\.cli\"?\s+app\b|cppn-studio(\.exe)?\"?\s+app\b", c):
        return "engine"
    if "ms-playwright" in c and "--headless" in c and "--type=" not in c:
        return "browser"
    if "-m pytest" in c or "vitest" in c:
        return "tests"
    return None


def port_of(cmd: str) -> int | None:
    m = re.search(r"--port[ =](\d+)", cmd)
    return int(m.group(1)) if m else None


def age_minutes(row: dict) -> float:
    started = datetime.fromisoformat(row["Started"].replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - started).total_seconds() / 60


def find(port: int | None, older: float) -> list[dict]:
    rows = processes()
    pids = {r["ProcessId"] for r in rows}
    found = []
    for r in rows:
        k = kind(r["CommandLine"])
        if k is None:
            continue
        if port is not None and (k != "engine" or port_of(r["CommandLine"]) != port):
            continue
        if k == "tests" and age_minutes(r) < older:
            continue
        # a launcher stub and the interpreter it starts share a command line: list the top one only
        parent = next((p for p in rows if p["ProcessId"] == r["ParentProcessId"]), None)
        if parent is not None and r["ParentProcessId"] in pids and kind(parent["CommandLine"]) == k:
            continue
        found.append({**r, "kind": k})
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, help="only the windowless engine on this port")
    ap.add_argument("--kill", action="store_true", help="stop what is found (with its child processes)")
    ap.add_argument("--older", type=float, default=30, help="test runs count after this many minutes (default 30)")
    args = ap.parse_args(argv)

    found = find(args.port, args.older)
    for r in found:
        cmd = " ".join(r["CommandLine"].split())
        print(f"{r['kind']:<8} pid {r['ProcessId']:<6} {age_minutes(r):7.0f} min  {cmd[:150]}")
    if args.kill and found:
        for r in found:
            subprocess.run(["taskkill", "/PID", str(r["ProcessId"]), "/T", "/F"], capture_output=True)
        time.sleep(1)
        found = find(args.port, args.older)
        for r in found:
            print(f"still running: pid {r['ProcessId']}")
    print("none left" if not found else f"{len(found)} left")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
