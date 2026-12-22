"""The tools the MCP server offers, as data: listing them needs no engine (and no PyTorch)."""

from __future__ import annotations

from ..export.options import FORMATS


class StudioError(ValueError):
    """A tool call that could not be carried out; the message is for the caller to read."""


def _obj(properties: dict, required: tuple = ()) -> dict:
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


_COMMANDS = {"type": "array", "items": {"type": "object"}, "description": "Engine commands, e.g. {\"op\": \"reseed\", \"id\": LAYER, \"seed\": 7}. docs/mcp.md lists them all."}
_WIDTH = {"type": "integer", "description": "Width in pixels; the height follows the canvas."}

TOOLS = [
    {"name": "open_project", "description": "Open a .cppn project. It is loaded into memory: the file is only written by save_project.", "inputSchema": _obj({"path": {"type": "string"}}, ("path",))},
    {"name": "new_project", "description": "Start a project with one random CPPN layer.", "inputSchema": _obj({"width": {"type": "integer"}, "height": {"type": "integer"}, "dpi": {"type": "number"}}, ("width", "height"))},
    {"name": "get_document", "description": "The canvas and every layer (bottom first; a group right after the layers in it) as JSON: ids, placement, network settings, masks, training settings.", "inputSchema": _obj({})},
    {"name": "list_presets", "description": "Network presets that apply_preset accepts.", "inputSchema": _obj({})},
    {"name": "apply_preset", "description": "Give a CPPN layer a preset's network (and its weights, when the preset has them).", "inputSchema": _obj({"layer": {"type": "string"}, "name": {"type": "string"}}, ("layer", "name"))},
    {"name": "apply", "description": "Change the document with engine commands. One call is one undo step; if a command fails, none are kept.", "inputSchema": _obj({"commands": _COMMANDS}, ("commands",))},
    {"name": "render", "description": "Look at the artwork: returns a picture of the canvas. `layer` shows one layer, or one group, alone, `target` the layers marked as training target.", "inputSchema": _obj({"width": _WIDTH, "layer": {"type": "string"}, "target": {"type": "boolean"}, "save_to": {"type": "string", "description": "Also write a PNG here."}})},
    {"name": "try_variations", "description": "Compare alternatives without changing the document: each variation's commands are applied, drawn and taken back. Returns one labelled contact sheet.", "inputSchema": _obj({"variations": {"type": "array", "items": _obj({"label": {"type": "string"}, "commands": _COMMANDS}, ("commands",))}, "width": {**_WIDTH, "description": "Width of each picture."}, "columns": {"type": "integer"}, "save_to": {"type": "string"}}, ("variations",))},
    {"name": "train", "description": "Train a CPPN layer toward its objectives (set them with the set_train command) for a number of steps or seconds, then stop. One undo step. Returns the losses and the result.", "inputSchema": _obj({"layer": {"type": "string"}, "steps": {"type": "integer"}, "seconds": {"type": "number"}}, ("layer",))},
    {"name": "list_fonts", "description": "Font families installed on this computer, each with its styles, for text layers (the add_text and set_text commands take a `font` family and a `style`).", "inputSchema": _obj({"query": {"type": "string", "description": "Only families whose name contains this."}})},
    {"name": "undo", "description": "Take back the last change.", "inputSchema": _obj({})},
    {"name": "redo", "description": "Bring back the change undo took away.", "inputSchema": _obj({})},
    {"name": "import_image", "description": "Bring an image file into the project. Returns its asset id, for add_image, masks and training objectives.", "inputSchema": _obj({"path": {"type": "string"}}, ("path",))},
    {"name": "save_project", "description": "Write the project to a .cppn file. Refuses to replace an existing file unless `overwrite` is true.", "inputSchema": _obj({"path": {"type": "string"}, "overwrite": {"type": "boolean"}}, ("path",))},
    {"name": "export", "description": "Export the artwork as an image file at any size.", "inputSchema": _obj({"path": {"type": "string"}, "width": _WIDTH, "format": {"type": "string", "enum": list(FORMATS)}, "supersample": {"type": "integer", "enum": [1, 2, 4]}, "overwrite": {"type": "boolean"}}, ("path",))},
]  # fmt: skip
