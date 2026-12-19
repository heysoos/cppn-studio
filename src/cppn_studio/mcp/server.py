"""A Model Context Protocol server over stdio: one JSON-RPC message per line."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from .. import __version__
from .studio import TOOLS, Studio, StudioError

PROTOCOL_VERSION = "2025-06-18"
INSTRUCTIONS = (
    "CPPN Studio: layered generative art from small neural networks. Open or start a project, read it with "
    "get_document, change it with apply (engine commands) and apply_preset, and look at the result with render. "
    "try_variations compares alternatives on one sheet without changing anything. Nothing is written to disk "
    "until save_project or export."
)


class Server:
    def __init__(self, studio: Studio):
        self.studio = studio

    def handle(self, msg: dict) -> dict | None:
        """Answer one message; None for notifications."""
        method, msg_id = msg.get("method"), msg.get("id")
        if msg_id is None:
            return None
        if method == "initialize":
            asked = (msg.get("params") or {}).get("protocolVersion")
            result = {
                "protocolVersion": asked if isinstance(asked, str) else PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "cppn-studio", "version": __version__},
                "instructions": INSTRUCTIONS,
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            params = msg.get("params") or {}
            try:
                result = {"content": self.studio.call(params.get("name"), params.get("arguments")), "isError": False}
            except StudioError as e:
                result = {"content": [{"type": "text", "text": str(e)}], "isError": True}
            except Exception as e:  # a bug must reach the caller as a message, not end the server
                result = {"content": [{"type": "text", "text": f"internal error: {type(e).__name__}: {e}"}], "isError": True}
        else:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"unknown method {method!r}"}}
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def serve(project: str | None = None) -> None:
    """Run until stdin closes. stdout carries only protocol messages; anything printed goes to stderr."""
    from ..device import get_device
    from ..render.bench import app_home

    out, sys.stdout = sys.stdout.buffer, sys.stderr
    with tempfile.TemporaryDirectory(prefix="cppn-studio-mcp-", ignore_cleanup_errors=True) as work:
        studio = Studio(get_device(), Path(work), presets_home=app_home())
        if project:
            studio.session.open(Path(project))
        server = Server(studio)
        for line in sys.stdin.buffer:
            if not line.strip():
                continue
            try:
                reply = server.handle(json.loads(line))
            except ValueError:
                reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "not JSON"}}
            if reply is not None:
                out.write(json.dumps(reply).encode("utf-8") + b"\n")
                out.flush()
