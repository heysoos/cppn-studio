"""A Model Context Protocol server over stdio: one JSON-RPC message per line.

The server itself is light: it answers Claude's start-up and tool list without PyTorch. The engine
(`worker.py`) runs in a child process started by the first tool call and stopped after a while
without one, keeping the document in a snapshot for the next call. An open Claude session keeps its
MCP server until the session ends, so an idle one should hold neither memory nor the GPU."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .. import __version__
from .tools import TOOLS, StudioError

PROTOCOL_VERSION = "2025-06-18"
INSTRUCTIONS = (
    "CPPN Studio: layered generative art from small neural networks. Open or start a project, read it with "
    "get_document, change it with apply (engine commands) and apply_preset, and look at the result with render. "
    "try_variations compares alternatives on one sheet without changing anything. Nothing is written to disk "
    "until save_project or export."
)


IDLE_SECONDS = 600.0  # an engine with no tool call for this long stops; the next call restarts it
RESTARTED = (
    "The engine had been idle and was restarted to free memory: the document is as it was, "
    "but undo cannot go back past this point."
)
_TOOL_NAMES = {t["name"] for t in TOOLS}


class Engine:
    """The engine in a child process, started on demand and stopped when idle (`idle` seconds; None never)."""

    def __init__(self, workdir: Path, project: str | None = None, idle: float | None = IDLE_SECONDS):
        self.workdir, self.project, self.idle = Path(workdir), project, idle
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.proc: subprocess.Popen | None = None
        self.meta: dict | None = None  # the snapshot to reopen, once an engine has stopped
        self._told = True  # whether the caller knows about the last restart
        self._lock = threading.RLock()
        self._timer: threading.Timer | None = None
        self._last = time.monotonic()
        self._starts = 0

    @property
    def _snapshot(self) -> Path:
        return self.workdir / "snapshot.cppn"

    def call(self, name: str, args: dict | None) -> list[dict]:
        if name not in _TOOL_NAMES:
            raise StudioError(f"there is no tool called {name!r}")
        with self._lock:
            self._cancel_timer()
            try:
                if self.proc is None:
                    self._start()
                reply = self._ask({"op": "call", "name": name, "args": args or {}})
            finally:
                self._last = time.monotonic()
                self._arm_timer()
            if "error" in reply:
                raise StudioError(reply["error"])
            content = reply["content"]
            if not self._told:
                content.append({"type": "text", "text": RESTARTED})
                self._told = True
            return content

    def stop(self) -> bool:
        """Stop the engine, keeping the document for the next call. False if it was not running or
        its document could not be written (then it keeps running)."""
        with self._lock:
            self._cancel_timer()
            if self.proc is None:
                return False
            try:
                reply = self._ask({"op": "stop", "path": str(self._snapshot)})
            except StudioError:
                return False  # it had already gone; _ask has forgotten it
            if "meta" not in reply:
                print(f"cppn-studio mcp: kept the engine running: {reply.get('error')}", file=sys.stderr)
                return False
            self.meta, self._told = reply["meta"], False
            self._end()
            shutil.rmtree(self.workdir / "engines" / str(self._starts), ignore_errors=True)  # its images are in the snapshot
            return True

    def close(self) -> None:
        """The server is ending: stop the engine without keeping anything."""
        with self._lock:
            self._cancel_timer()
            if self.proc is not None:
                self._end()
            shutil.rmtree(self.workdir / "engines", ignore_errors=True)

    # ------------------------------------------------------------------ inside

    def _start(self) -> None:
        self._starts += 1
        work = self.workdir / "engines" / str(self._starts)
        cmd = [sys.executable, "-m", "cppn_studio.mcp.worker", "--workdir", str(work)]
        if self.meta is not None:
            cmd += ["--restore", str(self._snapshot), "--meta", json.dumps(self.meta)]
        elif self.project:
            cmd += ["--project", str(Path(self.project).resolve())]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        # stderr is shared, so the engine's messages reach the client's log
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=flags, env=os.environ.copy())

    def _ask(self, message: dict) -> dict:
        proc = self.proc
        try:
            proc.stdin.write(json.dumps(message).encode("utf-8") + b"\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        except OSError:
            line = b""
        if not line:
            self._end()
            raise StudioError("the engine stopped unexpectedly; the next call starts it again, with the document as it was last kept (or a new one)")
        return json.loads(line)

    def _end(self) -> None:
        proc, self.proc = self.proc, None
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()

    def _arm_timer(self) -> None:
        if self.idle is None or self.proc is None:
            return
        self._timer = threading.Timer(self.idle, self._stop_if_idle)
        self._timer.daemon = True
        self._timer.start()

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _stop_if_idle(self) -> None:
        with self._lock:
            if self.proc is not None and time.monotonic() - self._last >= self.idle * 0.99:
                self.stop()


def _error(msg_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


class Server:
    def __init__(self, studio):
        self.studio = studio  # anything with call(name, args): an Engine, or a Studio in tests

    def answer(self, line: bytes) -> bytes | None:
        """The reply to one line, whatever is on it; None for notifications. Nothing a client sends
        may end the server: the document it holds would go with it."""
        try:
            msg = json.loads(line)
        except (ValueError, RecursionError):
            return json.dumps(_error(None, -32700, "not JSON")).encode("utf-8")
        try:
            reply = self.handle(msg)
            return None if reply is None else json.dumps(reply).encode("utf-8")
        except Exception as e:
            return json.dumps(_error(None, -32603, f"internal error: {type(e).__name__}")).encode("utf-8")

    def handle(self, msg) -> dict | None:
        """Answer one message; None for notifications."""
        if not isinstance(msg, dict):  # a batch too: the protocol no longer has them
            return _error(None, -32600, "Invalid Request: send one JSON object per line")
        method, msg_id = msg.get("method"), msg.get("id")
        if msg_id is None:
            return None
        if not isinstance(method, str):
            return _error(msg_id, -32600, "Invalid Request: no method")
        if not isinstance(msg.get("params") or {}, dict):
            return _error(msg_id, -32602, "params must be an object")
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
            return _error(msg_id, -32601, f"unknown method {method!r}")
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def serve(project: str | None = None, idle: float | None = IDLE_SECONDS) -> None:
    """Run until stdin closes. stdout carries only protocol messages; anything printed goes to stderr."""
    out, sys.stdout = sys.stdout.buffer, sys.stderr
    with tempfile.TemporaryDirectory(prefix="cppn-studio-mcp-", ignore_cleanup_errors=True) as work:
        engine = Engine(Path(work), project, idle)
        try:
            server = Server(engine)
            for line in sys.stdin.buffer:
                if not line.strip():
                    continue
                reply = server.answer(line)
                if reply is not None:
                    out.write(reply + b"\n")
                    out.flush()
        finally:
            engine.close()
