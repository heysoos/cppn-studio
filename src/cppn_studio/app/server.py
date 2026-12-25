"""The engine as a local web service: one WebSocket for edits and rasters, plus a few HTTP routes.

Message types are in frontend/src/protocol.ts. Every engine operation runs on the single Worker
thread; the event loop only receives messages, sets flags and forwards results.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import dataclasses
import io
import json
import math
import secrets
import struct
import threading
import time
import traceback
import zipfile
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..composite.compositor import composite_region
from ..document.groups import mask_frame
from ..document.model import BLEND_MODE_NAMES, CPPNLayer, GroupLayer, ImageLayer, Transform
from ..document.serialize import MASK_CHANNELS, DocumentError, validate_net
from ..effects import registry
from ..export.export import export_document, export_layers
from ..export.options import ExportCancelled, ExportOptions
from ..net.coords import Region, canvas_region, compose_affine, local_affine
from ..net.cppn import NetRegistry, load_matching, seeded_z
from ..net.presets import PRESETS
from ..project.file import ProjectError
from ..render.bench import DEFAULT_MADS_PER_SEC, app_home, Speeds, load_calibration
from ..render.layer import RenderCancelled, render_layer, render_mask
from ..render.progressive import render_progressive
from . import dialogs
from .places import Places
from .history import StepPictures
from .presets import PRESET_FIELDS, PresetError
from .session import CommandError, Session, apply_net_props, mask_key
from ..train.losses import vgg_weights_present
from ..text.routes import add_font_routes
from .worker import BACKGROUND, EXPORT, FAST, RENDER, Worker

INIT_FIELDS = ("init", "init_weight", "init_bias", "init_nu", "init_k", "init_groups")  # what a starting-weights preview may change

TRAIN_SLICE_S = 0.04  # a slice of training with nothing waiting; an edit or a picture ends it at the next step
TRAIN_STATUS_EVERY_S = 0.2
MERGE_STATUS_EVERY_S = 0.5
IN_FLIGHT = 2  # messages on their way to a window while the engine works on

USER_ERRORS = (CommandError, ProjectError, DocumentError, ValueError, OSError)
Z_JITTER = 0.35
MAX_PRESET_TILES = 120
COVER_SIDE = 4096  # the longest side of a selection's picture as the canvas is sent it


def encode_frame(header: dict, pixels: bytes) -> bytes:
    head = json.dumps(header).encode("utf-8")
    return struct.pack("<I", len(head)) + head + pixels


def decode_frame(data: bytes) -> tuple[dict, bytes]:
    (n,) = struct.unpack_from("<I", data)
    return json.loads(data[4 : 4 + n].decode("utf-8")), data[4 + n :]


def _to_bytes(t: torch.Tensor) -> bytes:
    return torch.round(t.clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy().tobytes()


def _pack(rgba: torch.Tensor) -> tuple[dict, bytes]:
    """A layer's (H, W, 4) picture as the canvas is sent it, without what it can fill in itself:
    an opaque one goes as RGB ("channels": 3), and of one with clear surroundings only the "box"
    [x, y, width, height] that holds everything not fully transparent, and a pixel around it, whose
    colours the canvas blends the edges with. Returns what to add to the header, and the pixels."""
    pixels = torch.round(rgba.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    alpha = pixels[..., 3]
    h, w = alpha.shape
    found = torch.cat([(alpha == 255).all().view(1), alpha.any(dim=1), alpha.any(dim=0)]).cpu().numpy()  # read once
    if found[0]:
        return {"channels": 3}, pixels[..., :3].contiguous().cpu().numpy().tobytes()
    rows, cols = np.flatnonzero(found[1 : 1 + h]), np.flatnonzero(found[1 + h :])
    if not len(rows):
        return {"box": [0, 0, 0, 0]}, b""
    y0, y1 = max(0, int(rows[0]) - 1), min(h, int(rows[-1]) + 2)
    x0, x1 = max(0, int(cols[0]) - 1), min(w, int(cols[-1]) + 2)
    if (x1 - x0) * (y1 - y0) == w * h:
        return {}, pixels.cpu().numpy().tobytes()
    return {"box": [x0, y0, x1 - x0, y1 - y0]}, pixels[y0:y1, x0:x1].contiguous().cpu().numpy().tobytes()


class Connection:
    """Thread-safe sends to one WebSocket client."""

    def __init__(self, ws: WebSocket, loop: asyncio.AbstractEventLoop):
        self.ws, self.loop = ws, loop
        self._lock = asyncio.Lock()
        self._sending = threading.Lock()
        self.closed = False
        self._going: deque[Future] = deque()  # what was sent from other threads and is not yet out, oldest first
        self.last_seq = 0  # the newest edit of this client's that the engine has applied
        self.stepped = 0  # the newest undo, redo or jump this client asked for that is done
        self.steps: tuple[list[dict], int] | None = None  # the history as this client has it: its steps, and the one it is at
        self.wants_pictures = False  # its History window is open
        self.pictured: dict[int, int] = {}  # the pictures of steps it has: step id -> the version drawn

    async def _send(self, payload) -> None:
        if self.closed:
            return
        async with self._lock:
            try:
                if isinstance(payload, bytes):
                    await self.ws.send_bytes(payload)
                else:
                    await self.ws.send_text(json.dumps(payload))
            except Exception:
                self.closed = True

    def send(self, payload) -> None:
        """Send from any thread, in order. The engine goes on with its work while a message is on
        its way, but not more than IN_FLIGHT messages ahead of a window that is slow to take them."""
        if self.closed:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            self.loop.create_task(self._send(payload))
        else:
            try:
                with self._sending:
                    self._going.append(asyncio.run_coroutine_threadsafe(self._send(payload), self.loop))
                    while len(self._going) > IN_FLIGHT:
                        self._going.popleft().result(timeout=30)
            except Exception:
                self.closed = True


class Engine:
    """Turns protocol messages into jobs on the worker."""

    def __init__(self, session: Session, worker: Worker, picker, mads_per_sec: float):
        self.session, self.worker, self.picker = session, worker, picker
        self.speeds = Speeds(mads_per_sec)
        self.places = Places(app_home())  # the folders each kind of file dialog last used, and recent projects
        if session.path:  # the project the app was started with, as from a double-clicked file
            self.places.add_recent(str(session.path))
        self.latest: dict[tuple, int] = {}
        self.export_cancel = threading.Event()
        self.last_render_ms = 0.0
        self._dialogs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cppn-dialog")
        self.presets = session.presets
        self.train_conn: Connection | None = None
        self.connections: set[Connection] = set()  # every open window
        self._connections_lock = threading.Lock()
        self._train_ticking = False
        self._train_sent = 0  # history rows already sent to train_conn
        self._train_reported = 0.0
        self._events_sent = -1  # session.events_version last sent to train_conn
        self._train_told = None  # (layer, status) last sent to train_conn
        self.pictures = StepPictures(session)  # of the steps in the history, for the History window
        self._dirty_told = False  # whether the last state sent called the project unsaved

    # --------------------------------------------------------------- helpers

    def notify(self, text: str, kind: str = "error") -> None:
        """Show `text` in every open window (from any thread): something the engine did on its own."""
        with self._connections_lock:
            windows = list(self.connections)
        for conn in windows:
            conn.send({"type": "notice", "message": text, "kind": kind})

    def _meta(self) -> dict:
        train = {"style": vgg_weights_present(), "text": False}
        return {"type": "meta", "presets": self.presets.list(), "blendModes": list(BLEND_MODE_NAMES), "train": train, "recent": self._recent(), "effects": registry.catalogue()}

    def _recent(self) -> list[dict]:
        """File > Open recent: each project with its picture (the mtime keeps a resaved one fresh)."""
        rows = []
        for i, path in enumerate(self.places.recent()):
            try:
                stamp = int(Path(path).stat().st_mtime)
            except OSError:
                continue
            rows.append({"path": path, "name": Path(path).name, "folder": str(Path(path).parent), "thumb": f"/api/recent/{i}/thumb?t={stamp}"})
        return rows

    def _then_remember(self, conn: Connection, fn):
        """Run `fn` (an open or a save) and, once it worked, put the project at the top of Open recent."""

        def run():
            result = fn()
            if self.session.path:
                self.places.add_recent(str(self.session.path))
                conn.send(self._meta())
            return result

        return run

    def _state(self, conn: Connection, **extra) -> dict:
        """The whole state, stamped with the newest edit of this client's it includes, so the client
        can ignore a state that is older than edits it is already showing."""
        self._dirty_told = self.session.dirty
        history = self._history(conn)
        return {"type": "state", **self.session.state(), **extra, **({"history": history} if history else {}), "ack": conn.last_seq, "stepped": conn.stepped}

    def _history(self, conn: Connection) -> dict | None:
        """What has changed in the history since this client was last told: its steps from `first` on, the
        first `keep` of them, then `steps`. None when nothing has. Every state it makes must be sent."""
        steps, at = self.session.history()
        had, was_at = conn.steps or ([], None)
        conn.steps = steps, at
        if had == steps and was_at == at:
            return None
        start = next((n for n, row in enumerate(had) if row["id"] == steps[0]["id"]), len(had))
        keep = 0
        for old, new in zip(had[start:], steps):
            if old != new:
                break
            keep += 1
        return {"first": steps[0]["id"], "keep": keep, "steps": steps[keep:], "at": at}

    def draw_step_picture(self) -> bool:
        """Spare work for the worker: draw one picture for the History windows that are open, and say
        whether there may be more to draw. Never while a run is going."""
        with self._connections_lock:
            windows = [c for c in self.connections if c.wants_pictures and not c.closed]
        trainer = self.session.trainer
        if not windows or (trainer is not None and trainer.status == "running"):
            self.pictures.rest()
            return False
        try:
            more = self.pictures.draw_next(lambda: self.worker.waiting > 0)
        except Exception as e:
            self._log_error("history picture", e)
            more = True  # that step is left without one
        for conn in windows:
            new = {i: (version, data) for i, (version, data) in self.pictures.kept.items() if data and conn.pictured.get(i) != version}
            conn.pictured = {i: version for i, (version, _) in self.pictures.kept.items()}
            if new:
                conn.send({"type": "step_pictures", "pictures": {i: "data:image/webp;base64," + base64.b64encode(data).decode("ascii") for i, (_, data) in new.items()}})
        return more

    def _layer(self, layer_id):
        for layer in self.session.doc.layers:
            if layer.id == layer_id:
                return layer
        return None

    def _log_error(self, what: str, e: BaseException) -> None:
        """Write a failure to `<home>/logs/errors.log`, with its traceback, for whoever fixes it."""
        self._log(what, "".join(traceback.format_exception(type(e), e, e.__traceback__)))

    def _log(self, what: str, text: str) -> None:
        try:
            folder = Path(self.session.home) / "logs"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "errors.log"
            if path.exists() and path.stat().st_size > 2_000_000:  # keep one older log, no more
                path.replace(folder / "errors.old.log")
            with path.open("a", encoding="utf-8") as f:
                f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {what}\n{text}\n")
        except OSError:
            pass  # a log that cannot be written must not stop the engine

    def _quiet_error(self, conn: Connection, what: str, e: BaseException, ack=None) -> None:
        """A failure the user did not ask to hear about (an edit, a picture): logged, and the UI
        is told only so it stops waiting."""
        self._log_error(what, e)
        error = {"type": "error", "message": str(e), "quiet": True}
        if ack is not None:
            error["ack"] = ack
        conn.send(error)

    def _run(self, conn: Connection, fn, ack=None, command: bool = True, shown: bool = False, what: str = "") -> None:
        """Queue `fn` on the worker; afterwards send the state, preceded by an error if it failed.
        An error is shown only when `shown` (opening, saving: the user asked for a file);
        otherwise it is logged and sent quiet."""

        def job():
            extra = {}
            try:
                result = fn()
                if isinstance(result, dict):
                    extra = result
            except Exception as e:  # always answer, so the UI is never left waiting on an acknowledgement
                if shown:
                    message = str(e) if isinstance(e, USER_ERRORS) else f"unexpected error: {e!r}"
                    self._log_error(what, e)
                    error = {"type": "error", "message": message}
                    if ack is not None:
                        error["ack"] = ack
                    conn.send(error)
                else:
                    self._quiet_error(conn, what, e, ack)
            self._train_changed()  # an edit, an undo or opening a project may have ended the run
            conn.send(self._state(conn, **extra))

        self.worker.submit(job, command=command)

    def _step(self, conn: Connection, msg: dict, go) -> None:
        """Queue an undo, a redo or a jump; the state that follows says it is done, whether it worked or not."""

        def run():
            conn.stepped = max(conn.stepped, int(msg.get("asked", 0)))
            return go()

        self._run(conn, run, what=msg["type"])

    # -------------------------------------------------------------- messages

    def handle(self, conn: Connection, msg: dict) -> None:
        """Called on the event loop for every message; must not block."""
        kind = msg.get("type")
        s = self.session
        if kind == "hello":
            conn.last_seq = int(msg.get("seq", 0))
            conn.send(self._meta())
            self._run(conn, lambda: None)
            self.train_conn = conn  # a reopened window takes over the training reports
            self.worker.submit(lambda: self._train_status(reset=True), priority=FAST)
        elif kind == "cmd":

            def run_cmd():
                if isinstance(msg.get("seq"), int):
                    conn.last_seq = max(conn.last_seq, msg["seq"])
                s.notes.clear()
                s.on_merge = self._merge_status(conn)
                try:
                    created = s.apply(msg["cmd"], msg.get("gesture"))
                finally:
                    for note in s.notes:
                        conn.send({"type": "notice", "message": note, "kind": "info"})
                if s.events_version != self._events_sent:  # the run's event log gained a change
                    self._train_status()
                return {"created": created} if created else None

            self._run(conn, run_cmd, ack=msg.get("seq"), what=f"cmd {json.dumps(msg.get('cmd'))[:500]}")
        elif kind == "copy":

            def copy_them():
                layers = [str(i) for i in msg.get("layers") or []]
                if msg.get("selection") is not None:  # the pixels inside a selection, of the first layer
                    on = "mask" if msg.get("on") == "mask" else "layer"
                    return {"copied": s.copy_pixels(layers[0] if layers else "", msg["selection"], on, bool(msg.get("merged")))}
                return {"copied": s.copy_layers(layers)}

            self._run(conn, copy_them, what="copy")
        elif kind == "place_example":

            def place():
                layer_id = s.place_example(str(msg.get("kind")), msg.get("above"))
                layer = self._layer(layer_id)
                effect = next((e for e in reversed(layer.effects) if e.kind == msg["kind"]), None) if layer else None
                return {"created": effect.id, "select": layer_id} if effect else None

            self._run(conn, place, what="place_example")
        elif kind == "undo":
            self._step(conn, msg, s.undo)
        elif kind == "redo":
            self._step(conn, msg, s.redo)
        elif kind == "jump":  # to a step picked in the history
            step = int(msg["step"])
            self._step(conn, msg, lambda: s.jump(step))
        elif kind == "remember":  # pictures of selections the window may still ask for (among the edits, in their order)
            pictures = {str(i) for i in msg["pictures"]}
            self.worker.submit(lambda: s.remembered.__setitem__(conn, pictures), command=True)
        elif kind == "step_pictures":  # the History window opened or closed
            conn.wants_pictures = bool(msg.get("on"))
            self.worker.submit(lambda: None, priority=BACKGROUND)  # what it needs is drawn once there is nothing else to do
        elif kind == "new":
            self._run(conn, lambda: s.new(msg["width"], msg["height"], msg["dpi"], msg.get("background")), shown=True, what="new")
        elif kind == "open":
            self._run(conn, self._then_remember(conn, lambda: s.open(Path(msg["path"]))), shown=True, what="open")
        elif kind == "save":
            self._run(conn, self._then_remember(conn, lambda: s.save(Path(msg["path"]) if msg.get("path") else None) and None), shown=True, what="save")
        elif kind == "recover":
            self._run(conn, lambda: s.recover(bool(msg.get("accept"))), shown=True, what="recover")
        elif kind == "preset":
            try:
                if msg["action"] == "save":
                    layer = self._layer(msg["layer"])
                    if not isinstance(layer, CPPNLayer):
                        raise PresetError("select a CPPN layer to save its network as a preset")
                    self.presets.save(msg["name"], layer.net)
                else:
                    self.presets.delete(msg["name"])
            except (PresetError, OSError) as e:
                conn.send({"type": "error", "message": str(e)})
            conn.send(self._meta())
        elif kind == "train":
            self._train(conn, msg)
        elif kind == "render":
            self._render(conn, msg)
        elif kind == "variations":
            self._variations(conn, msg)
        elif kind == "export":
            self.export_cancel.clear()
            self._export(conn, msg)
        elif kind == "cancel_export":
            self.export_cancel.set()
        elif kind == "pick":
            self._pick(conn, msg)
        elif kind == "watch_grads":  # the weights view wants (or no longer wants) the run's gradients
            on = bool(msg.get("on"))
            self.worker.submit(lambda: s.set_watch_grads(on), priority=FAST)
        elif kind == "ui_error":  # something in the page crashed; the native window has no console
            steps = msg.get("steps")
            last = " → ".join(str(step)[:80] for step in steps[-10:]) if isinstance(steps, list) else ""
            self._log(
                f"UI: {str(msg.get('what'))[:100]} (v{__version__}, build {str(msg.get('build'))[:40]})",
                f"Open: {str(msg.get('view'))[:300]}\nLast: {last or 'nothing yet'}\n{str(msg.get('error'))[:8000]}",
            )
        else:
            self._quiet_error(conn, "message", ValueError(f"unknown message type {kind!r}"))

    def _merge_status(self, conn: Connection):
        """What a merge of many tiles calls between them: pictures that wait are drawn (the canvas can still
        be moved about), and the window is told how far it is. Edits wait for the merge to end."""
        told = time.perf_counter()

        def between(done: int, total: int) -> None:
            nonlocal told
            self.worker.run_waiting(edits=False)
            if time.perf_counter() - told >= MERGE_STATUS_EVERY_S:
                told = time.perf_counter()
                conn.send({"type": "notice", "message": f"Merging… {round(100 * done / total)}%", "kind": "info"})

        return between

    # --------------------------------------------------------------- training

    def _train(self, conn: Connection, msg: dict) -> None:
        action = msg["action"]
        s = self.session
        self.train_conn = conn

        def act():
            if action == "start":
                s.train_start(msg["layer"])
                self._train_sent = 0
            elif action == "pause":
                s.train_pause()
            elif action == "resume":
                s.train_resume()
            elif action == "stop":
                s.train_stop()
            elif action == "anchor":
                s.train_anchor(msg["layer"])
            elif action == "reset":  # forget where training left off; the picture stays
                s.train_reset(msg["layer"])
            else:
                raise CommandError(f"unknown training action {action!r}")

        def job():
            try:
                act()
            except Exception as e:
                self._log_error("train", e)
                conn.send({"type": "error", "message": str(e) if isinstance(e, USER_ERRORS) else f"training could not start: {e}"})
            self._train_status(reset=action == "start")
            conn.send(self._state(conn))  # undo labels, trained steps and render keys may have changed
            if s.trainer is not None and s.trainer.status == "running" and not self._train_ticking:
                self._train_ticking = True
                self.worker.submit(self._train_tick, priority=BACKGROUND)

        self.worker.submit(job, command=True)

    def _between_chunks(self) -> bool:
        """Between the chunks of a heavy training step: let waiting renders and quick jobs run,
        since they only read, and say whether the step should give way to an edit."""
        worker = self.worker
        if worker.commands_pending:
            return True
        before = worker.commands_run
        worker.run_waiting()
        return worker.commands_run != before or worker.commands_pending > 0  # a render may have let an edit through

    def _train_changed(self) -> None:
        """Report the run's status if it is no longer what the window was last told: a run that
        an edit ended must not go on being shown as training."""
        trainer = self.session.trainer
        now = (trainer.layer_id, trainer.status) if trainer is not None else None
        if self.train_conn is not None and self._train_told is not None and now != self._train_told:
            self._train_status()

    def _train_tick(self) -> None:
        """One slice of training on the worker; queues the next while the run goes on."""
        s, conn = self.session, self.train_conn
        result = s.train_run(TRAIN_SLICE_S, between=self._between_chunks, waiting=lambda: self.worker.waiting > 0)
        trainer = s.trainer
        running = result is not None and trainer is not None and trainer.status == "running"
        if result is not None and conn is not None:
            if result["preview"]:
                conn.send({"type": "keys", **s.keys()})
            now = time.perf_counter()
            if not running or now - self._train_reported >= TRAIN_STATUS_EVERY_S:
                self._train_reported = now
                self._train_status()
            if not running or s.dirty != self._dirty_told:  # the finished run is now an undo step; the first step made the project unsaved
                conn.send(self._state(conn))
        if running:
            self.worker.submit(self._train_tick, priority=BACKGROUND)
        else:
            self._train_ticking = False

    def _train_status(self, reset: bool = False) -> None:
        conn, trainer = self.train_conn, self.session.trainer
        if conn is None:
            return
        self._train_told = (trainer.layer_id, trainer.status) if trainer is not None else None
        if trainer is None:
            conn.send({"type": "train_status", "layer": None, "status": "idle", "reset": True, "history": [], "events": []})
            return
        if reset or self._train_sent > len(trainer.history):  # thinned since the last report: resend it all
            reset, self._train_sent = True, 0
        rows = trainer.history[self._train_sent :]
        self._train_sent = len(trainer.history)
        msg = {"type": "train_status", **trainer.info(), "history": rows, "reset": reset}
        if reset or self.session.events_version != self._events_sent:  # the whole log, only when it changed
            self._events_sent = self.session.events_version
            msg["events"] = self.session.train_events_of(trainer.layer_id)
        conn.send(msg)

    def _pick(self, conn: Connection, msg: dict) -> None:
        def run():
            try:
                path = self.picker(msg["purpose"], msg.get("hint"), self.places.folder(msg["purpose"]))
                if path:
                    self.places.remember(msg["purpose"], path)
            except Exception as e:
                conn.send({"type": "error", "message": f"could not open a file dialog: {e}"})
                path = None
            conn.send({"type": "picked", "purpose": msg["purpose"], "req": msg.get("req"), "path": path})

        self._dialogs.submit(run)

    def _render(self, conn: Connection, msg: dict) -> None:
        layer_id, kind, req = msg["layer"], msg["kind"], msg["req"]
        # a newer request from the same view replaces an older one; views that each show this
        # layer (the layer list, the Train tab, the Layer tab) name their own slot so none starves
        slot = (layer_id, kind, msg.get("slot", ""))
        self.latest[slot] = req

        def superseded() -> bool:
            return self.latest.get(slot) != req

        def picture_key(layer) -> str | None:
            return s.mask_key(layer) if kind == "mask" else s.state_key(layer)

        started: dict = {}

        def should_cancel() -> bool:
            """Let waiting edits run now, and give up only if one of them changed this picture."""
            if superseded():
                return True
            if self.worker.commands_pending:
                self.worker.run_commands()
                layer = self._layer(layer_id)
                return superseded() or layer is None or picture_key(layer) != started["key"]
            return False

        s = self.session

        def job(passes=None):
            """`passes` is the rest of a render whose quick first pass has been sent: the full
            pass waits its turn behind the other layers' quick ones, so that a view of many
            layers is whole, if rough, before any of it is sharp."""
            if superseded():
                return
            layer = self._layer(layer_id)
            region = Region(**msg["region"])
            header = {"kind": kind, "layer": layer_id, "req": req, "region": msg["region"]}
            try:
                if layer is None or (kind == "mask" and layer.mask is None):
                    conn.send({"type": "render_none", "layer": layer_id, "kind": kind, "req": req})
                    return
                key = picture_key(layer)
                if passes is not None and key != started.get("key"):
                    passes = None  # an edit changed this picture while the full pass waited: start again
                started["key"] = key
                if kind == "mask":
                    mask = render_mask(layer, s.doc.canvas, region, s.ctx, apply_invert=False)
                    to_local = local_affine(layer.mask.transform if not layer.mask.layer else Transform())
                    if layer.mask.linked and not layer.mask.layer:
                        to_local = compose_affine(to_local, local_affine(mask_frame(layer)))
                    # the image and the switch the raster was made with: a stroke can replace both at once
                    made_from = {"asset": layer.mask.asset, "invert": layer.mask.invert}
                    head = {**header, **made_from, "key": key, "width": region.width, "height": region.height, "final": True, "toLocal": to_local}
                    conn.send(encode_frame(head, _to_bytes(mask)))
                    return
                header["toLocal"] = local_affine(mask_frame(layer))  # lets the UI re-project this raster while the layer is dragged
                if isinstance(layer, ImageLayer):
                    header["asset"] = layer.asset
                if passes is None and kind == "thumb":
                    passes = iter([render_layer(layer, s.doc.canvas, region, s.ctx, should_cancel)])
                elif passes is None:
                    speed = self.speeds.px_per_sec(layer.net) if isinstance(layer, CPPNLayer) else float("inf")
                    passes = render_progressive(layer, s.doc.canvas, region, s.ctx, speed, should_cancel)
                    started["spent"] = 0.0  # seconds drawing, not counting the wait between passes
                start = drawing = time.perf_counter()
                edits = self.worker.commands_run
                for rgba in passes:
                    h, w = rgba.shape[:2]
                    final = (w, h) == (region.width, region.height)
                    packed, pixels = _pack(rgba) if kind == "layer" else ({}, _to_bytes(rgba))  # waits for the picture to be drawn
                    if isinstance(layer, CPPNLayer) and self.worker.commands_run == edits:
                        self.speeds.drew(layer.net, w * h, time.perf_counter() - drawing)
                    conn.send(encode_frame({**header, **packed, "key": key, "width": w, "height": h, "final": final}, pixels))
                    drawing = time.perf_counter()
                    if not final and kind == "layer":
                        started["spent"] += time.perf_counter() - start
                        rest = passes
                        self.worker.submit(lambda: job(rest), priority=priority)
                        return
                if kind == "layer":
                    self.last_render_ms = (started["spent"] + time.perf_counter() - start) * 1000.0
            except RenderCancelled:
                if not superseded():
                    self.worker.submit(job, priority=priority)  # an edit changed this picture: draw the new one
            except Exception as e:
                self._quiet_error(conn, "render", e)
                conn.send({"type": "render_none", "layer": layer_id, "kind": kind, "req": req})

        # masks, thumbnails and image layers take milliseconds: do not make them wait behind network renders
        layer_now = self._layer(layer_id)
        priority = FAST if kind != "layer" or not isinstance(layer_now, (CPPNLayer, GroupLayer)) else RENDER
        self.worker.submit(job, priority=priority)

    def _variations(self, conn: Connection, msg: dict) -> None:
        layer_id, mode, req = msg["layer"], msg["mode"], msg["req"]
        count, size = int(msg.get("count", 9)), int(msg.get("size", 96))
        slot = (layer_id, mode if mode in ("preset", "init") else "variations")
        self.latest[slot] = req

        def job():
            layer = self._layer(layer_id)
            if self.latest.get(slot) != req or not isinstance(layer, CPPNLayer):
                return
            s = self.session
            canvas = s.doc.canvas
            scale = size / max(canvas.width_px, canvas.height_px)
            region = canvas_region(canvas, max(1, round(canvas.width_px * scale)), max(1, round(canvas.height_px * scale)))
            candidates = []
            # preset mode: the recipes to draw come from the UI, which has merged in what the user
            # locked ({name, net, z?}); without them, every preset as it is stored
            items = msg.get("items") if mode in ("preset", "init") else []
            if items is None and mode == "preset":
                items = [{"name": p["name"], "net": p["net"], "z": p.get("z")} for p in self.presets.list()]
            items = (items or [])[:MAX_PRESET_TILES]
            names = [str(item.get("name", "")) for item in items]
            for item in items:
                # this layer's seed (and latent, unless the preset has its own), in the preset's network
                candidate = copy.deepcopy(layer)
                candidate.id = f"variation-{secrets.token_hex(4)}"
                try:
                    if mode == "init":  # the layer as it is, drawn afresh from its seed the way asked
                        if set(item["net"]) - set(INIT_FIELDS):
                            raise ValueError("only starting-weight settings")
                        apply_net_props(candidate, item["net"])
                    else:
                        apply_net_props(candidate, {k: v for k, v in item["net"].items() if k in PRESET_FIELDS}, item.get("z"))
                    validate_net(candidate.net, candidate.z)
                except Exception:
                    candidate = None  # a recipe this version cannot build: its tile stays empty
                candidates.append(candidate)
            for _ in range(0 if mode in ("preset", "init") else count):
                candidate = copy.deepcopy(layer)
                if mode == "seed":
                    candidate.id = f"variation-{secrets.token_hex(4)}"
                    candidate.net.seed = secrets.randbelow(1_000_000)
                    candidate.z = seeded_z(candidate.net.seed, candidate.net.z_dim)
                else:
                    noise = torch.randn(candidate.net.z_dim) * min(5.0, max(0.0, float(msg.get("scale", Z_JITTER))))
                    candidate.z = [float(a + b) for a, b in zip(layer.z, noise.tolist())]
                candidates.append(candidate)
            conn.send(
                {
                    "type": "variations",
                    "layer": layer_id,
                    "mode": mode,
                    "req": req,
                    "items": [{"seed": c.net.seed, "z": c.z} if c is not None else None for c in candidates],
                    "names": names,
                }
            )
            # seed candidates need their own throwaway weights; z candidates reuse the layer's
            # Image inputs made from a layer read the document's pictures, as drawn on the canvas.
            scratch = dataclasses.replace(s.ctx, nets=NetRegistry(s.ctx.device))
            try:
                for index, candidate in enumerate(candidates):
                    if candidate is None:
                        continue
                    ctx = s.ctx if mode == "z" else scratch
                    try:
                        weights = self.presets.weights(names[index]) if mode == "preset" else None
                        if weights:
                            load_matching(scratch.nets.get(candidate), weights)
                        rgba = render_layer(candidate, canvas, region, ctx, lambda: self.latest.get(slot) != req)
                    except RenderCancelled:
                        raise
                    except Exception:
                        if mode not in ("preset", "init"):
                            raise
                        continue  # a saved preset this version cannot build: leave its tile empty
                    head = {"kind": "variation", "layer": layer_id, "req": req, "index": index, "width": region.width, "height": region.height, "final": True}
                    conn.send(encode_frame(head, _to_bytes(rgba)))
            except RenderCancelled:
                pass
            except Exception as e:
                self._quiet_error(conn, "variations", e)
            finally:
                s.ctx.nets.get(layer)  # point the shared network back at the real layer's settings

        self.worker.submit(job)

    def _export(self, conn: Connection, msg: dict) -> None:
        def job():
            s = self.session
            try:
                opts = ExportOptions(**msg["options"])

                def progress(stage):
                    return lambda done, total: conn.send({"type": "export_progress", "stage": stage, "done": done, "total": total})

                export_document(s.doc, s.ctx, Path(msg["path"]), opts, progress("image"), self.export_cancel.is_set)
                if msg.get("layersDir"):
                    export_layers(s.doc, s.ctx, Path(msg["layersDir"]), opts, progress("layers"), self.export_cancel.is_set)
                conn.send({"type": "export_done", "path": msg["path"]})
            except ExportCancelled:
                conn.send({"type": "export_cancelled"})
            except Exception as e:  # always answer: the UI is showing "exporting" until it hears back
                message = str(e) if isinstance(e, (TypeError, *USER_ERRORS)) else f"export failed: {e}"
                self._log_error("export", e)
                conn.send({"type": "error", "message": message})

        self.worker.submit(job, priority=EXPORT)


LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _hostname(value: str) -> str:
    """The host part of a Host header or an Origin, without scheme, port or IPv6 brackets."""
    host = value.split("://", 1)[-1].split("/", 1)[0]
    if host.startswith("["):
        return host[1:].split("]", 1)[0]
    return host.rsplit(":", 1)[0] if ":" in host else host


class LocalOnly:
    """Refuses anything not addressed to, and not coming from, this computer.

    The engine opens and writes files the UI names, so a web page in the user's browser must not be
    able to reach it: its Origin is not local, and a DNS-rebinding page's Host is not local."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope.get("headers", [])}
            origin = headers.get("origin")
            local = _hostname(headers.get("host", "")) in LOCAL_HOSTS and (origin is None or _hostname(origin) in LOCAL_HOSTS)
            if not local:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await JSONResponse({"message": "CPPN Studio only answers this computer"}, status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


class _UI(StaticFiles):
    """The built UI. The page is checked for a newer build every time it is opened; the files it
    names carry a hash of their contents, so those can be kept."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(session: Session, static_dir: Path | None, picker=None, mads_per_sec: float | None = None) -> FastAPI:
    worker = Worker(on_idle=session.release_memory)  # a quiet engine gives its video memory back
    if mads_per_sec is None:
        mads_per_sec = load_calibration(app_home()) or DEFAULT_MADS_PER_SEC
    engine = Engine(session, worker, picker or dialogs.pick, mads_per_sec)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        worker.stop()

    worker.spare = engine.draw_step_picture
    asked: dict = {}  # the newest request for a picture of which only the newest counts

    app = FastAPI(title="CPPN Studio", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(LocalOnly)
    app.state.worker = worker
    app.state.engine = engine
    app.state.session = session

    @app.websocket("/ws")
    async def socket(ws: WebSocket):
        await ws.accept()
        conn = Connection(ws, asyncio.get_running_loop())
        with engine._connections_lock:
            engine.connections.add(conn)
        try:
            while True:
                try:
                    msg = json.loads(await ws.receive_text())
                except ValueError:
                    engine._quiet_error(conn, "message", ValueError("messages must be JSON"))
                    continue
                try:
                    engine.handle(conn, msg)
                except (KeyError, TypeError) as e:
                    engine._quiet_error(conn, f"malformed {msg.get('type')!r} message", e)
        except WebSocketDisconnect:
            pass
        finally:
            conn.closed = True
            with engine._connections_lock:
                engine.connections.discard(conn)
            worker.submit(lambda: session.remembered.pop(conn, None), command=True)

    @app.post("/api/assets")
    async def upload(request: Request, name: str = "image.png"):
        data = await request.body()
        try:
            return await asyncio.wrap_future(worker.submit(lambda: session.import_asset(data, name), command=True))
        except CommandError as e:
            return JSONResponse({"message": str(e)}, status_code=400)

    @app.get("/api/assets/{asset_id}/thumb")
    async def asset_thumb(asset_id: str, size: int = 96):
        def make():
            arr = session.ctx.assets.image(asset_id)
            if arr.dtype != np.uint8:
                arr = (arr.astype(np.float64) / np.iinfo(arr.dtype).max * 255).astype(np.uint8)
            image = Image.fromarray(arr, "RGBA")
            image.thumbnail((max(16, min(size, 512)),) * 2)
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            return buf.getvalue()

        try:
            return Response(await asyncio.wrap_future(worker.submit(make, priority=FAST)), media_type="image/png")
        except Exception:
            return JSONResponse({"message": "no such image"}, status_code=404)

    @app.get("/api/assets/{asset_id}/cover")
    async def asset_cover(asset_id: str):
        """A selection's picture for the canvas: how much is selected, in the alpha of a white PNG. One
        longer than COVER_SIDE is made smaller. `X-Strongest`: the most that is selected anywhere, 0 to 255."""
        try:
            assets = session.ctx.assets
            arr, has_alpha = await asyncio.wrap_future(worker.submit(lambda: (assets.image(asset_id), assets.has_alpha(asset_id)), priority=FAST))
        except Exception:
            return JSONResponse({"message": "no such image"}, status_code=404)

        def make() -> tuple[bytes, int]:
            grey = arr[..., 3] if has_alpha else arr[..., 0]
            if not has_alpha and not (np.array_equal(grey, arr[..., 1]) and np.array_equal(grey, arr[..., 2])):  # a colour image
                grey = arr[..., :3].mean(axis=-1)
            if grey.dtype != np.uint8:
                grey = np.rint(grey * (255.0 / np.iinfo(arr.dtype).max)).astype(np.uint8)
            strongest = int(grey.max())
            alpha = Image.fromarray(np.ascontiguousarray(grey), "L")
            by = math.ceil(max(alpha.size) / COVER_SIDE)
            if by > 1:
                alpha = alpha.reduce(by)
            buf = io.BytesIO()
            Image.merge("LA", (Image.new("L", alpha.size, 255), alpha)).save(buf, format="PNG", compress_level=1)
            return buf.getvalue(), strongest

        data, strongest = await asyncio.to_thread(make)  # off the engine's thread: a big one takes a while
        return Response(data, media_type="image/png", headers={"X-Strongest": str(strongest), "Cache-Control": "no-store"})

    @app.get("/api/layers/{layer_id}/original")
    async def layer_original(layer_id: str, size: int = 160):
        """The picture a layer's keep-the-original objectives compare against."""

        def make():
            arr = session.original_image(layer_id, size)
            if arr is None:
                return None
            buf = io.BytesIO()
            Image.fromarray(arr, "RGB").save(buf, format="PNG")
            return buf.getvalue()

        data = await asyncio.wrap_future(worker.submit(make, priority=FAST))
        if data is None:
            return JSONResponse({"message": "this layer has no original kept"}, status_code=404)
        return Response(data, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/layers/{layer_id}/aim/{objective_id}")
    async def objective_aim(layer_id: str, objective_id: str, size: int = 160, outside: str | None = None, plain: bool = False):
        """What a picture objective trains the layer toward, its fade in the alpha; `outside`
        shows it as another Outside choice would, `plain` the target itself."""

        def make():
            buf = io.BytesIO()
            Image.fromarray(session.objective_aim(layer_id, objective_id, size, outside, plain), "RGBA").save(buf, format="PNG")
            return buf.getvalue()

        try:
            data = await asyncio.wrap_future(worker.submit(make, priority=FAST))
        except CommandError as e:
            return JSONResponse({"message": str(e)}, status_code=404)
        return Response(data, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/layers/{layer_id}/edges/{objective_id}")
    async def objective_edges(layer_id: str, objective_id: str, size: int = 112):
        """The target's edges as an image goal's mix reads them, light on dark."""

        def make():
            buf = io.BytesIO()
            Image.fromarray(session.objective_edges(layer_id, objective_id, size), "L").save(buf, format="PNG")
            return buf.getvalue()

        try:
            data = await asyncio.wrap_future(worker.submit(make, priority=FAST))
        except CommandError as e:
            return JSONResponse({"message": str(e)}, status_code=404)
        return Response(data, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/layers/{layer_id}/chart/{objective_id}")
    async def objective_chart(layer_id: str, objective_id: str, size: int = 128):
        """The data a goal's chart draws: the layer beside what the goal aims at."""
        try:
            data = await asyncio.wrap_future(worker.submit(lambda: session.objective_chart(layer_id, objective_id, size), priority=FAST))
        except CommandError as e:
            return JSONResponse({"message": str(e)}, status_code=404)
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    @app.get("/api/layers/{layer_id}/samples")
    async def training_samples(layer_id: str, most: int = 2000):
        """Where a training step looks: the grid, Area's box, Scatter's points."""
        try:
            data = await asyncio.wrap_future(worker.submit(lambda: session.training_samples(layer_id, max(1, min(most, 5000))), priority=FAST))
        except CommandError as e:
            return JSONResponse({"message": str(e)}, status_code=404)
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    @app.get("/api/layers/{layer_id}/patches")
    async def training_patches(layer_id: str):
        """The patches a layer's training looks at: the last step's while it trains, an example otherwise."""
        try:
            data = await asyncio.wrap_future(worker.submit(lambda: session.training_patches(layer_id), priority=FAST))
        except CommandError as e:
            return JSONResponse({"message": str(e)}, status_code=404)
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    @app.get("/api/surroundings")
    async def surroundings(x: int, y: int, w: int, h: int, width: int, height: int):
        """The art past the canvas's edges, for reframing: what a canvas of [x, y, w, h] of this one's pixels would
        show, `width` by `height` pixels large. 409 when a newer one is asked for or an edit comes: ask again."""
        if not (1 <= w <= 1 << 20 and 1 <= h <= 1 << 20 and 1 <= width <= 4096 and 1 <= height <= 4096):
            return JSONResponse({"message": "that is no size to draw"}, status_code=400)
        asked["surroundings"] = mine = object()

        def make():
            stop = lambda: asked["surroundings"] is not mine or worker.commands_pending  # noqa: E731
            if stop():
                return None
            try:
                pixels = session.surroundings((x, y, w, h), width, height, stop)
            except RenderCancelled:
                return None
            buf = io.BytesIO()
            Image.fromarray(pixels, "RGBA").save(buf, format="WEBP", quality=90, method=0)
            return buf.getvalue()

        data = await asyncio.wrap_future(worker.submit(make, priority=RENDER))
        if data is None:
            return JSONResponse({"message": "drawn again later"}, status_code=409)
        return Response(data, media_type="image/webp", headers={"Cache-Control": "no-store"})

    @app.get("/api/layers/{layer_id}/mask")
    async def layer_mask(layer_id: str, size: int = 64):
        """A layer's mask over the whole canvas, white where the layer shows: the thumbnail in the layer list."""

        def make():
            layer = next((l for l in session.doc.layers if l.id == layer_id), None)
            if layer is None or layer.mask is None:
                return None
            canvas = session.doc.canvas
            scale = max(16, min(int(size), 512)) / max(canvas.width_px, canvas.height_px)
            region = canvas_region(canvas, max(1, round(canvas.width_px * scale)), max(1, round(canvas.height_px * scale)))
            with torch.no_grad():
                mask = render_mask(layer, canvas, region, session.ctx)
            buf = io.BytesIO()
            Image.fromarray((mask.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy(), "L").save(buf, format="PNG")
            return buf.getvalue()

        data = await asyncio.wrap_future(worker.submit(make, priority=FAST))
        if data is None:
            return JSONResponse({"message": "this layer has no mask"}, status_code=404)
        return Response(data, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/layers/{layer_id}/history")
    async def layer_history(layer_id: str):
        """The losses of a layer's training so far, for the chart when no run is going."""
        return JSONResponse(await asyncio.wrap_future(worker.submit(lambda: session.train_history(layer_id), priority=FAST)), headers={"Cache-Control": "no-store"})

    @app.get("/api/layers/{layer_id}/weights")
    async def layer_weights(layer_id: str, ref: int = 0):
        """The layer's weights as a chain of matrices, for the weights view; with ?ref=1, also the
        weights to show the change from."""
        try:
            got = await asyncio.wrap_future(worker.submit(lambda: session.weights(layer_id, ref=bool(ref)), priority=FAST))
        except CommandError as e:
            return JSONResponse({"message": str(e)}, status_code=404)
        return JSONResponse(got, headers={"Cache-Control": "no-store"})

    @app.get("/api/layers/{layer_id}/grads")
    async def layer_grads(layer_id: str):
        """Which way the run pulls the layer's weights, while its gradients are watched; else null."""
        got = await asyncio.wrap_future(worker.submit(lambda: session.grads(layer_id), priority=FAST))
        return JSONResponse(got, headers={"Cache-Control": "no-store"})

    @app.get("/api/recent/{index}/thumb")
    async def recent_thumb(index: int):
        # the picture saved inside a recent project, for File > Open recent
        recent = engine.places.recent()
        try:
            with zipfile.ZipFile(recent[index]) as z:
                return Response(z.read("thumb.png"), media_type="image/png", headers={"Cache-Control": "max-age=86400"})
        except (IndexError, KeyError, OSError, zipfile.BadZipFile):
            return JSONResponse({"message": "no picture"}, status_code=404)

    @app.get("/api/assets/{asset_id}/info")
    async def asset_info(asset_id: str, mask: str | None = None, invert: bool = False):
        """`mask`: the channel it is read through as a mask; `content` is then the box around what that shows."""
        try:
            assets = session.ctx.assets
            if mask not in (None, *MASK_CHANNELS):
                raise ValueError(mask)
            content_of = (lambda: assets.content_box(asset_id)) if mask is None else lambda: assets.mask_box(asset_id, mask, invert)
            width, height, content = await asyncio.wrap_future(
                worker.submit(lambda: (*assets.size(asset_id), content_of()), priority=FAST)
            )
        except Exception:
            return JSONResponse({"message": "no such image"}, status_code=404)
        # content: the box around what is not transparent, 0 to 1 across and down (the Ctrl+T frame)
        return {"id": asset_id, "width": width, "height": height, "content": list(content) if content else None}

    @app.get("/api/status")
    async def status():
        cuda = session.device.type == "cuda"
        free, total = torch.cuda.mem_get_info() if cuda else (0, 0)
        return {
            "device": session.device.type,
            "gpuName": torch.cuda.get_device_name(0) if cuda else "CPU",
            "vramUsed": total - free,
            "vramTotal": total,
            "lastRenderMs": engine.last_render_ms,
            "version": __version__,
        }

    @app.get("/api/debug/composite")
    async def debug_composite(x0: float, y0: float, x1: float, y1: float, width: int, height: int, target: bool = False):
        region = Region(x0, y0, x1, y1, width, height)
        data = await asyncio.wrap_future(worker.submit(lambda: _to_bytes(composite_region(session.doc, region, session.ctx, target=target))))
        return Response(data, media_type="application/octet-stream")

    add_font_routes(app)

    if static_dir is not None and (Path(static_dir) / "index.html").is_file():
        app.mount("/", _UI(directory=static_dir, html=True), name="ui")
    else:

        @app.get("/")
        async def missing_ui():
            return HTMLResponse(
                "<p>The CPPN Studio interface has not been built yet. Install from a release zip, which has it "
                "built, or run <code>npm install</code> and <code>npm run build</code> in the "
                "<code>frontend</code> folder, then restart.</p>"
            )

    return app
