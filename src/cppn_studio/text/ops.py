"""The commands that make and edit text layers, mixed into the Session (app/session.py).

    {"op": "add_text", "props": {...}, "transform": {...}, "above": id, "id": id}
    {"op": "set_text", "id": id, "props": {...}}

`props` takes any of TEXT_PROPS. The layer's name follows its text until it is renamed.
"""

from __future__ import annotations

import dataclasses

from ..document.model import TEXT_SCRIPTS, TextLayer, Transform
from ..factory import new_text_layer
from .fonts import default_index

TEXT_PROPS = (
    "text", "font", "style", "size", "leading", "tracking", "kerning", "align", "color",
    "stroke_color", "stroke_width", "stroke_position", "hscale", "vscale", "baseline", "caps", "bold", "italic", "underline", "script", "box",
)
NAME_LENGTH = 32
_LABELS = {"text": "Type text", "font": "Change font", "style": "Change font style", "size": "Change type size", "box": "Resize text box"}


def text_name(text: str) -> str:
    """A text layer's name: its first line that is not blank, shortened."""
    line = next((l.strip() for l in text.splitlines() if l.strip()), "")
    if not line:
        return "Text"
    return line if len(line) <= NAME_LENGTH else line[: NAME_LENGTH - 1].rstrip() + "…"


def text_key(layer: TextLayer) -> list:
    """What the layer's raster depends on besides its transform and the canvas: its type and the
    font file that draws it (installing the font it names changes it)."""
    face, _ = default_index().resolve(layer.font, layer.style)
    return [{name: getattr(layer, name) for name in TEXT_PROPS}, face.path if face else None, face.index if face else None]


def _set_props(layer: TextLayer, props: dict, error) -> None:
    for key, value in props.items():
        if key not in TEXT_PROPS:
            raise error(f"unknown text property {key!r}")
        if key == "text" and not isinstance(value, str):
            raise error("text must be a string")
        if key in ("bold", "italic", "underline", "caps", "kerning") and not isinstance(value, bool):
            raise error(f"{key} must be true or false")
        if key == "script" and value not in TEXT_SCRIPTS:
            raise error(f"script must be one of {TEXT_SCRIPTS}")
        if key == "box" and value is not None:
            if not isinstance(value, (list, tuple)) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
                raise error("a text box is [width, height] in points, or null")
            value = [float(v) for v in value]
        if key in ("size", "tracking", "stroke_width", "hscale", "vscale", "baseline") and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        setattr(layer, key, value)
    if not layer.named:
        layer.name = text_name(layer.text)


class TextOps:
    def _op_add_text(self, doc, cmd):
        """A text layer: point text, or paragraph text when props has a box."""
        from ..app.session import CommandError, _find

        layer = new_text_layer("Text")
        _set_props(layer, cmd.get("props", {}), CommandError)
        if "name" in cmd:
            layer.name, layer.named = str(cmd["name"]), True
        if cmd.get("transform"):
            unknown = set(cmd["transform"]) - {f.name for f in dataclasses.fields(Transform)} - {"scale"}  # scale: both axes, as before 0.3
            if unknown:
                raise CommandError(f"unknown transform property {sorted(unknown)[0]!r}")
            layer.transform = Transform(**{**dataclasses.asdict(Transform()), **cmd["transform"]})
        self._own_id(doc, layer, cmd)
        index = doc.layers.index(_find(doc, cmd["above"])) + 1 if cmd.get("above") else len(doc.layers)
        doc.layers.insert(index, layer)
        return "Add text", layer.id, {}

    def _op_set_text(self, doc, cmd):
        from ..app.session import CommandError, _find

        layer = _find(doc, cmd["id"])
        if not isinstance(layer, TextLayer):
            raise CommandError(f"layer {layer.name!r} is not a text layer")
        props = cmd["props"]
        _set_props(layer, props, CommandError)
        return (_LABELS.get(next(iter(props)), "Edit type") if len(props) == 1 else "Edit type"), None, {}
