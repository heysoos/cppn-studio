"""The engine half of the MCP server: a child process that holds the document, PyTorch and the GPU.

The server starts it on the first tool call and stops it when it has been idle, so an open Claude
session costs little between uses. One JSON message per line on stdin and stdout:
  {"op": "call", "name": ..., "args": {...}}  ->  {"content": [...]} or {"error": "..."}
  {"op": "stop", "path": ...}                 ->  {"meta": {...}}, the document written to `path`, then exit
It exits when stdin closes, so it never outlives the server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cppn_studio.mcp.worker")
    p.add_argument("--workdir", required=True)
    p.add_argument("--project", help="a .cppn project to open")
    p.add_argument("--restore", help="a snapshot written by an earlier engine")
    p.add_argument("--meta", help="the snapshot's name and unsaved state, as JSON")
    args = p.parse_args(argv)

    out, sys.stdout = sys.stdout.buffer, sys.stderr  # stdout carries only replies

    def reply(message: dict) -> None:
        out.write(json.dumps(message).encode("utf-8") + b"\n")
        out.flush()

    from ..device import get_device
    from ..render.bench import app_home
    from .studio import Studio, StudioError

    studio = Studio(get_device(), Path(args.workdir), presets_home=app_home())
    if args.restore:
        studio.restore(Path(args.restore), json.loads(args.meta or "{}"))
    elif args.project:
        studio.session.open(Path(args.project))

    for line in sys.stdin.buffer:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except (ValueError, RecursionError) as e:  # nested deeper than can be read here
            reply({"error": f"the call could not be read: {type(e).__name__}"})
            continue
        if msg.get("op") == "stop":
            try:
                reply({"meta": studio.snapshot(Path(msg["path"]))})
            except Exception as e:
                reply({"error": f"{type(e).__name__}: {e}"})
                continue  # the document could not be kept: carry on rather than lose it
            return
        try:
            reply({"content": studio.call(msg.get("name"), msg.get("args"))})
        except StudioError as e:
            reply({"error": str(e)})
        except Exception as e:  # a bug must reach the caller as a message, not end the engine
            reply({"error": f"internal error: {type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
