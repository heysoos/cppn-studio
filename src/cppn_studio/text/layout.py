"""Where each character of a text layer goes, in text pixels: the layer's own frame at scale 1,
where one unit is one canvas pixel, x to the right, y down, the origin at the layer's origin.

Point text starts on its first baseline at the origin (left aligned), is centred on it, or ends
at it. Paragraph text fills a box whose top-left corner is the origin: lines wrap at spaces (a word
too long for the box breaks between letters), spaces at the end of a line hang outside it, and
lines that do not fit in the box are not drawn (they stay in the text: the layout overflows, and
shows them again when the box grows to `fit`).

The UI lays text out with the same rules (frontend/src/text/layout.ts): keep the two in step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .metrics import advance, kern

AUTO_LEADING = 1.2  # of the type size, as in Photoshop
ALIGNS = ("left", "center", "right", "justify")


@dataclass
class Glyph:
    index: int  # the character's place in the text
    ch: str  # as drawn (after all caps)
    x: float  # where the pen starts it, on its line's baseline
    y: float  # the baseline, raised by the baseline shift
    advance: float


@dataclass
class Line:
    start: int  # first character
    end: int  # one past the last, not counting the line break
    y: float  # baseline
    x: float  # left end
    width: float  # to the end of the last character that is not a space
    carets: list[float] = field(default_factory=list)  # x of each caret place start..end
    visible: bool = True


@dataclass
class Layout:
    glyphs: list[Glyph]
    lines: list[Line]
    size: float  # the type size in pixels
    ascent: float  # above the baseline, pixels
    descent: float  # below it, pixels (positive)
    bounds: tuple[float, float, float, float]  # x0, y0, x1, y1
    overflow: bool = False  # a paragraph box too short for its text: some lines are hidden
    fit: float = 0.0  # the box height that shows every line
    rules: list[tuple[float, float, float, float]] = field(default_factory=list)  # underlines: x0, x1, top, bottom


def pixels(pt: float, dpi: float) -> float:
    return pt * dpi / 72.0


def upper(ch: str) -> str:
    u = ch.upper()
    return u if len(u) == 1 else ch


def layout(
    text: str,
    metrics: dict,
    dpi: float,
    *,
    size: float,
    leading: float | None = None,
    tracking: float = 0.0,
    kerning: bool = True,
    align: str = "left",
    hscale: float = 1.0,
    vscale: float = 1.0,
    baseline: float = 0.0,
    caps: bool = False,
    underline: bool = False,
    script: str = "none",
    box: list[float] | None = None,
) -> Layout:
    base_px = pixels(size, dpi)
    lead = pixels(leading if leading is not None else size * AUTO_LEADING, dpi)
    upm = metrics["upm"]
    grow, rise = 1.0, 0.0  # sub- and superscript: the size it is drawn at, and its lift in ems
    if script in ("sub", "super"):
        key = "subscript" if script == "sub" else "superscript"
        grow = min(0.9, max(0.4, metrics.get(key + "Size", upm * 0.65) / upm))
        rise = metrics.get(key + "Offset", upm * (0.14 if script == "sub" else 0.33)) / upm
        rise = rise if script == "super" else -rise
    size_px = base_px * grow
    k = size_px / upm
    track = tracking / 1000.0 * size_px
    shift = pixels(baseline, dpi) + rise * base_px * vscale
    ascent = metrics["ascender"] * k * vscale
    descent = -metrics["descender"] * k * vscale
    chars = [upper(c) if caps else c for c in text]
    adv = [advance(metrics, c) * k * hscale for c in chars]
    width = box[0] if box else None

    def place(start: int, end: int) -> list[float]:
        xs, pen = [], 0.0
        for i in range(start, end):
            if i > start and kerning:
                pen += kern(metrics, chars[i - 1], chars[i]) * k * hscale
            xs.append(pen)
            pen += adv[i] + track
        return xs

    spans: list[tuple[int, int, bool]] = []  # start, end, last line of its paragraph
    a = 0
    while True:
        b = text.find("\n", a)
        b = len(text) if b < 0 else b
        spans += _break(chars, adv, a, b, width, place)
        if b == len(text):
            break
        a = b + 1

    glyphs, lines, rules = [], [], []
    thick = metrics.get("underlineThickness", upm * 0.05) * k * vscale
    drop = -metrics.get("underlinePosition", -upm * 0.1) * k * vscale
    for n, (start, end, last) in enumerate(spans):
        xs = place(start, end)
        ink = end
        while ink > start and chars[ink - 1] == " ":
            ink -= 1
        w = xs[ink - 1 - start] + adv[ink - 1] if ink > start else 0.0
        if align == "justify" and width is not None and not last:
            gaps = [i for i in range(start, ink) if chars[i] == " "]
            if gaps:
                extra = (width - w) / len(gaps)
                added = 0.0
                for i in range(start, end):
                    xs[i - start] += added
                    if chars[i] == " " and i < ink:
                        added += extra
                w = width
        if width is None:
            x0 = {"center": -w / 2, "right": -w}.get(align, 0.0)
        else:
            x0 = {"center": (width - w) / 2, "right": width - w}.get(align, 0.0)
        y = (ascent if box else 0.0) + n * lead
        carets = [x0 + x for x in xs]
        carets.append(x0 + (xs[-1] + adv[end - 1] if end > start else 0.0))
        visible = box is None or y + descent <= box[1] + 1e-6
        lines.append(Line(start, end, y, x0, w, carets, visible))
        if visible:
            glyphs += [Glyph(i, chars[i], x0 + xs[i - start], y - shift, adv[i]) for i in range(start, end)]
            if underline and w > 0:
                mid = y - shift + drop
                rules.append((x0, x0 + w, mid - thick / 2, mid + thick / 2))

    if box:
        bounds = (0.0, 0.0, float(box[0]), float(box[1]))
    else:
        x0 = min(l.x for l in lines)
        x1 = max(l.x + l.width for l in lines)
        bounds = (x0, -ascent - max(shift, 0.0), x1, lines[-1].y + descent - min(shift, 0.0))
    overflow = any(not l.visible for l in lines)
    fit = lines[-1].y - lines[0].y + ascent + descent
    return Layout(glyphs, lines, size_px, ascent, descent, bounds, overflow, fit, rules)


def _break(chars, adv, a: int, b: int, width: float | None, place) -> list[tuple[int, int, bool]]:
    """One paragraph's lines: greedy, breaking after a run of spaces, or between letters when a
    word alone is too wide."""
    if width is None or b - a <= 1:
        return [(a, b, True)]
    out = []
    start = a
    while True:
        xs = place(start, b)
        cut = None
        for i in range(start + 1, b):
            if chars[i] == " " or xs[i - start] + adv[i] <= width:
                continue
            opening = next((p for p in range(i, start, -1) if chars[p - 1] == " " and chars[p] != " "), None)
            cut = opening if opening is not None else i
            break
        if cut is None:
            out.append((start, b, True))
            return out
        out.append((start, cut, False))
        start = cut


def layout_layer(layer, metrics: dict, dpi: float) -> Layout:
    return layout(
        layer.text,
        metrics,
        dpi,
        size=layer.size,
        leading=layer.leading,
        tracking=layer.tracking,
        kerning=layer.kerning,
        align=layer.align,
        hscale=layer.hscale,
        vscale=layer.vscale,
        baseline=layer.baseline,
        caps=layer.caps,
        underline=layer.underline,
        script=layer.script,
        box=layer.box,
    )
