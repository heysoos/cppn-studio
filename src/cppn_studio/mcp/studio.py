"""The tools the MCP server offers, over one headless Session."""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ..app.presets import PRESET_FIELDS, PresetStore
from ..app.session import CommandError, Session
from ..composite.compositor import composite_region, flatten, layer_rgba
from ..document.model import CPPNLayer, ImageLayer, TextLayer
from ..document.serialize import DocumentError
from ..export.export import export_document
from ..export.options import FORMATS, ExportOptions
from ..net.coords import canvas_region
from ..project.file import ProjectError

MAX_RENDER_WIDTH = 2048
MAX_VARIATIONS = 24
MAX_TRAIN_SECONDS = 300.0
LABEL_HEIGHT = 18
SHEET_GAP = 6


class StudioError(ValueError):
    """A tool call that could not be carried out; the message is for the caller to read."""


def _obj(properties: dict, required: tuple = ()) -> dict:
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


_COMMANDS = {"type": "array", "items": {"type": "object"}, "description": "Engine commands, e.g. {\"op\": \"reseed\", \"id\": LAYER, \"seed\": 7}. docs/mcp.md lists them all."}
_WIDTH = {"type": "integer", "description": "Width in pixels; the height follows the canvas."}

TOOLS = [
    {"name": "open_project", "description": "Open a .cppn project. It is loaded into memory: the file is only written by save_project.", "inputSchema": _obj({"path": {"type": "string"}}, ("path",))},
    {"name": "new_project", "description": "Start a project with one random CPPN layer.", "inputSchema": _obj({"width": {"type": "integer"}, "height": {"type": "integer"}, "dpi": {"type": "number"}}, ("width", "height"))},
    {"name": "get_document", "description": "The canvas and every layer (bottom first) as JSON: ids, placement, network settings, masks, training settings.", "inputSchema": _obj({})},
    {"name": "list_presets", "description": "Network presets that apply_preset accepts.", "inputSchema": _obj({})},
    {"name": "apply_preset", "description": "Give a CPPN layer a preset's network (and its weights, when the preset has them).", "inputSchema": _obj({"layer": {"type": "string"}, "name": {"type": "string"}}, ("layer", "name"))},
    {"name": "apply", "description": "Change the document with engine commands. One call is one undo step; if a command fails, none are kept.", "inputSchema": _obj({"commands": _COMMANDS}, ("commands",))},
    {"name": "render", "description": "Look at the artwork: returns a picture of the canvas. `layer` shows one layer alone, `target` the layers marked as training target.", "inputSchema": _obj({"width": _WIDTH, "layer": {"type": "string"}, "target": {"type": "boolean"}, "save_to": {"type": "string", "description": "Also write a PNG here."}})},
    {"name": "try_variations", "description": "Compare alternatives without changing the document: each variation's commands are applied, drawn and taken back. Returns one labelled contact sheet.", "inputSchema": _obj({"variations": {"type": "array", "items": _obj({"label": {"type": "string"}, "commands": _COMMANDS}, ("commands",))}, "width": {**_WIDTH, "description": "Width of each picture."}, "columns": {"type": "integer"}, "save_to": {"type": "string"}}, ("variations",))},
    {"name": "train", "description": "Train a CPPN layer toward its objectives (set them with the set_train command) for a number of steps or seconds, then stop. One undo step. Returns the losses and the result.", "inputSchema": _obj({"layer": {"type": "string"}, "steps": {"type": "integer"}, "seconds": {"type": "number"}}, ("layer",))},
    {"name": "list_fonts", "description": "Font families installed on this computer, each with its styles, for text layers (the add_text and set_text commands take a `font` family and a `style`).", "inputSchema": _obj({"query": {"type": "string", "description": "Only families whose name contains this."}})},
    {"name": "undo", "description": "Take back the last change.", "inputSchema": _obj({})},
    {"name": "redo", "description": "Bring back the change undo took away.", "inputSchema": _obj({})},
    {"name": "import_image", "description": "Bring an image file into the project. Returns its asset id, for add_image, masks and training objectives.", "inputSchema": _obj({"path": {"type": "string"}}, ("path",))},
    {"name": "save_project", "description": "Write the project to a .cppn file. Refuses to replace an existing file unless `overwrite` is true.", "inputSchema": _obj({"path": {"type": "string"}, "overwrite": {"type": "boolean"}}, ("path",))},
    {"name": "export", "description": "Export the artwork as an image file at any size.", "inputSchema": _obj({"path": {"type": "string"}, "width": _WIDTH, "format": {"type": "string", "enum": list(FORMATS)}, "supersample": {"type": "integer", "enum": [1, 2, 4]}, "overwrite": {"type": "boolean"}}, ("path",))},
]  # fmt: skip


def _text(value) -> dict:
    return {"type": "text", "text": value if isinstance(value, str) else json.dumps(value)}


def _picture(rgb: np.ndarray) -> dict:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
    return {"type": "image", "data": base64.b64encode(buf.getvalue()).decode(), "mimeType": "image/jpeg"}


class Studio:
    def __init__(self, device, workdir: Path, presets_home: Path | None = None, seed: int | None = None):
        # The session gets a home of its own, so its saves never discard the app's crash-recovery file.
        self.session = Session(device, Path(workdir), Path(workdir) / "home", seed)
        if presets_home is not None:
            self.session.presets = PresetStore(presets_home)

    def call(self, name: str, args: dict | None) -> list[dict]:
        """Run a tool; returns MCP content items. Raises StudioError with a message for the caller."""
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None or name not in {t["name"] for t in TOOLS}:
            raise StudioError(f"there is no tool called {name!r}")
        try:
            return handler(**(args or {}))
        except StudioError:
            raise
        except (CommandError, ProjectError, DocumentError, ValueError, OSError, TypeError) as e:
            raise StudioError(str(e)) from e
        except torch.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise StudioError("not enough video memory for that; try a smaller size") from e

    # ------------------------------------------------------------------ helpers

    def _summary(self) -> str:
        s, c = self.session, self.session.doc.canvas
        lines = [f"{s.path.name if s.path else 'Untitled'}: {c.width_px} x {c.height_px} px at {c.dpi:g} dpi, {len(s.doc.layers)} layer(s), bottom first:"]
        for layer in s.doc.layers:
            if isinstance(layer, TextLayer):
                what = f"text {layer.text[:40]!r} in {layer.font} {layer.style} {layer.size:g}pt"
            else:
                what = f"widths {layer.net.widths}" if isinstance(layer, CPPNLayer) else f"asset {layer.asset}" if isinstance(layer, ImageLayer) else layer.fill
            flags = "".join(f" [{f}]" for f, on in (("hidden", not layer.visible), ("target", layer.target), ("clip", layer.clip), ("mask", layer.mask is not None)) if on)
            lines.append(f"  {layer.id}  {layer.name!r}  {layer.kind}  {layer.blend} {layer.opacity:.0%}  {what}{flags}")
        return "\n".join(lines)

    def _layer(self, layer_id: str):
        layer = next((l for l in self.session.doc.layers if l.id == layer_id), None)
        if layer is None:
            raise StudioError(f"there is no layer {layer_id!r}; get_document lists them")
        return layer

    def _draw(self, width: int = 512, layer: str | None = None, target: bool = False) -> np.ndarray:
        """(h, w, 3) uint8: the canvas, one layer alone, or the target layers."""
        s, c = self.session, self.session.doc.canvas
        width = max(32, min(int(width), MAX_RENDER_WIDTH))
        region = canvas_region(c, width, max(1, round(width * c.height_px / c.width_px)))
        with torch.no_grad():
            rgba = layer_rgba(self._layer(layer), c, region, s.ctx) if layer else composite_region(s.doc, region, s.ctx, target=target)
            rgb = flatten(rgba, c.background)
        return torch.round(rgb.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()

    @staticmethod
    def _write_png(rgb: np.ndarray, path: str) -> str:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(out, format="PNG")
        return f"saved {out}"

    # -------------------------------------------------------------------- tools

    def _tool_open_project(self, path: str):
        self.session.open(Path(path))
        return [_text(self._summary())]

    def _tool_new_project(self, width: int, height: int, dpi: float = 300.0):
        self.session.new(width, height, dpi)
        return [_text(self._summary())]

    def _tool_get_document(self):
        return [_text(self._summary()), _text(self.session.state()["doc"])]

    def _tool_list_presets(self):
        lines = []
        for p in self.session.presets.list():
            net = p["net"]
            detail = f"widths {net.get('widths')}" + (f", inputs {net['inputs']}" if "inputs" in net else "")
            lines.append(f"{p['name']}: {detail}" + ("  (with weights)" if p.get("weights") else ""))
        return [_text("\n".join(lines))]

    def _tool_apply_preset(self, layer: str, name: str):
        preset = next((p for p in self.session.presets.list() if p["name"] == name), None)
        if preset is None:
            raise StudioError(f"there is no preset called {name!r}; list_presets shows them")
        props = {k: v for k, v in preset["net"].items() if k in PRESET_FIELDS}
        self.session.apply({"op": "apply_preset", "id": layer, "name": name, "props": props, "z": preset.get("z")})
        return [_text(f"applied {name}")]

    def _tool_apply(self, commands: list):
        created = [c for c in self.session.apply_all(commands) if c]
        return [_text(f"applied {len(commands)} command(s)" + (f"; new layer ids: {', '.join(created)}" if created else ""))]

    def _tool_render(self, width: int = 512, layer: str | None = None, target: bool = False, save_to: str | None = None):
        rgb = self._draw(width, layer, target)
        return [_picture(rgb)] + ([_text(self._write_png(rgb, save_to))] if save_to else [])

    def _tool_try_variations(self, variations: list, width: int = 256, columns: int | None = None, save_to: str | None = None):
        if not 1 <= len(variations) <= MAX_VARIATIONS:
            raise StudioError(f"give between 1 and {MAX_VARIATIONS} variations")
        width = max(64, min(int(width), 512))
        tiles, notes = [], []
        for n, v in enumerate(variations, 1):
            label = str(v.get("label") or n)
            try:
                with self.session.trial(v["commands"]):
                    tiles.append((label, self._draw(width)))
            except (CommandError, DocumentError, KeyError, TypeError) as e:
                tiles.append((f"{label}: failed", None))
                notes.append(f"{label}: {e}")
        sheet = self._sheet(tiles, width, max(1, min(int(columns or min(4, len(tiles))), len(tiles))))
        return [_picture(sheet)] + [_text(t) for t in (["\n".join(notes)] if notes else []) + ([self._write_png(sheet, save_to)] if save_to else [])]

    def _sheet(self, tiles: list, width: int, columns: int) -> np.ndarray:
        c = self.session.doc.canvas
        height = max(1, round(width * c.height_px / c.width_px))
        rows = -(-len(tiles) // columns)
        cell_w, cell_h = width + SHEET_GAP, height + LABEL_HEIGHT + SHEET_GAP
        sheet = Image.new("RGB", (columns * cell_w + SHEET_GAP, rows * cell_h + SHEET_GAP), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for i, (label, rgb) in enumerate(tiles):
            x, y = SHEET_GAP + (i % columns) * cell_w, SHEET_GAP + (i // columns) * cell_h
            if rgb is not None:
                sheet.paste(Image.fromarray(rgb), (x, y))
            draw.text((x + 2, y + height + 3), label[: max(8, width // 6)], fill=(230, 230, 230))
        return np.asarray(sheet)

    def _tool_train(self, layer: str, steps: int | None = None, seconds: float | None = None):
        if steps is None and seconds is None:
            raise StudioError("say how long to train: steps or seconds")
        s = self.session
        limit = min(float(seconds), MAX_TRAIN_SECONDS) if seconds is not None else MAX_TRAIN_SECONDS
        s.train_start(layer)
        trainer, started = s.trainer, time.perf_counter()
        first = trainer.step  # a layer trained before carries on from where it stopped
        until = None if steps is None else first + int(steps)
        try:
            while trainer.status == "running" and (until is None or trainer.step < until):
                left = limit - (time.perf_counter() - started)
                if left <= 0:
                    break
                s.train_run(min(0.25, left), until_step=until)
        finally:
            s.train_stop()
        report = {"steps": trainer.step - first, "seconds": round(time.perf_counter() - started, 2), "loss": trainer.last["total"], "objectives": trainer.last["objectives"]}
        if trainer.message:
            report["stopped"] = trainer.message
        return [_text(report), _picture(self._draw(512))]

    def _tool_list_fonts(self, query: str = ""):
        from ..text.fonts import default_index

        families: dict[str, list[str]] = {}
        for face in default_index().faces():
            if query.lower() in face.family.lower():
                families.setdefault(face.family, []).append(face.style)
        if not families:
            return [_text(f"no installed font family has {query!r} in its name")]
        return [_text("\n".join(f"{family}: {', '.join(styles)}" for family, styles in families.items()))]

    def _tool_undo(self):
        return [_text("undone" if self.session.undo() else "nothing to undo")]

    def _tool_redo(self):
        return [_text("redone" if self.session.redo() else "nothing to redo")]

    def _tool_import_image(self, path: str):
        return [_text(self.session.import_asset(Path(path).read_bytes(), Path(path).name))]

    def _tool_save_project(self, path: str, overwrite: bool = False):
        target = Path(path)
        if target.exists() and not overwrite:
            raise StudioError(f"{target} already exists; pass overwrite to replace it, or choose another name")
        target.parent.mkdir(parents=True, exist_ok=True)
        return [_text(f"saved {self.session.save(target)}")]

    def _tool_export(self, path: str, width: int | None = None, format: str = "png8", supersample: int = 1, overwrite: bool = False):
        target, c = Path(path), self.session.doc.canvas
        if target.exists() and not overwrite:
            raise StudioError(f"{target} already exists; pass overwrite to replace it, or choose another name")
        width = c.width_px if width is None else int(width)
        height = max(1, round(width * c.height_px / c.width_px))
        target.parent.mkdir(parents=True, exist_ok=True)
        export_document(self.session.doc, self.session.ctx, target, ExportOptions(width, height, c.dpi, format, supersample))
        return [_text(f"exported {width} x {height} px to {target}")]
