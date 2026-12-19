"""A face's metrics, read once from the font file: units per em, ascender and descender, each
character's advance and the pair kerning. The UI is sent the same numbers (`/api/fonts/{id}/metrics`)
and lays text out with the same rules (frontend/src/text/layout.ts), so its preview and the
engine's picture put every glyph in the same place.

Kerning follows HarfBuzz: every lookup of the GPOS `kern` feature adds its value, and within a
lookup the first subtable that covers the pair decides; a font without one uses its `kern` table.
Glyphs are named by the characters that reach them, so the UI needs no glyph ids.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

from .fonts import FontFace

_cache: OrderedDict[tuple, dict] = OrderedDict()
_lock = threading.Lock()


def font_metrics(face: FontFace) -> dict:
    key = (face.path, face.index)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    metrics = read_metrics(face.path, face.index)
    with _lock:
        _cache[key] = metrics
        while len(_cache) > 32:
            _cache.popitem(last=False)
    return metrics


def read_metrics(path: str, index: int = 0) -> dict:
    from fontTools.ttLib import TTFont

    font = TTFont(path, fontNumber=index, lazy=True)
    upm = font["head"].unitsPerEm
    hhea = font["hhea"]
    os2 = font["OS/2"] if "OS/2" in font else None
    use_typo = os2 is not None and bool(os2.fsSelection & (1 << 7))
    ascender = os2.sTypoAscender if use_typo else hhea.ascent
    descender = os2.sTypoDescender if use_typo else hhea.descent
    cmap = font.getBestCmap() or {}
    hmtx = font["hmtx"].metrics
    order = font.getGlyphOrder()
    advances = {str(cp): hmtx[g][0] for cp, g in cmap.items() if g in hmtx}
    chars: dict[str, list[int]] = {}  # glyph name -> the characters that map to it
    for cp, g in cmap.items():
        chars.setdefault(g, []).append(cp)
    post = font["post"] if "post" in font else None
    thickness = int(getattr(post, "underlineThickness", 0) or 0) or round(upm * 0.05)
    position = int(getattr(post, "underlinePosition", 0) or 0) or -round(upm * 0.1)
    return {
        "upm": upm,
        "underlinePosition": position,  # of the line's middle, up from the baseline (negative: below)
        "underlineThickness": thickness,
        **_script_values(os2, upm),
        "ascender": ascender,
        "descender": descender,
        "lineGap": os2.sTypoLineGap if use_typo else hhea.lineGap,
        "capHeight": getattr(os2, "sCapHeight", 0) or round(ascender * 0.7),
        "xHeight": getattr(os2, "sxHeight", 0) or round(ascender * 0.5),
        "missing": hmtx[order[0]][0] if order else upm // 2,
        "advances": advances,
        "kern": _kerning(font, chars),
    }


def _script_values(os2, upm: int) -> dict:
    """OS/2's own sub- and superscript size and offset, or the conventional ones: 0.65 of the size,
    a superscript raised 0.33 em, a subscript lowered 0.14 em."""
    def get(name: str, fallback: float) -> int:
        v = getattr(os2, name, 0) or 0
        return int(v) if v > 0 else round(upm * fallback)

    return {
        "subscriptSize": get("ySubscriptYSize", 0.65),
        "subscriptOffset": get("ySubscriptYOffset", 0.14),
        "superscriptSize": get("ySuperscriptYSize", 0.65),
        "superscriptOffset": get("ySuperscriptYOffset", 0.33),
    }


def _value(record) -> int:
    return int(getattr(record, "XAdvance", 0) or 0) if record is not None else 0


def _kerning(font, chars: dict[str, list[int]]) -> list[list[dict]]:
    """Lookups, each a list of subtables: {"pairs": {"l,r": v}} or
    {"left": {cp: class}, "right": {cp: class}, "values": [[v]]}."""
    lookups = []
    if "GPOS" in font:
        table = font["GPOS"].table
        indices: list[int] = []
        for record in table.FeatureList.FeatureRecord if table.FeatureList else []:
            if record.FeatureTag == "kern":
                indices += [i for i in record.Feature.LookupListIndex if i not in indices]
        for i in sorted(indices):
            lookup = table.LookupList.Lookup[i]
            subtables = []
            for st in lookup.SubTable:
                kind = lookup.LookupType
                if kind == 9:
                    kind, st = st.ExtensionLookupType, st.ExtSubTable
                if kind != 2:
                    continue
                subtables.append(_pair_subtable(st, chars))
            if subtables:
                lookups.append(subtables)
        if lookups:
            return lookups
    if "kern" in font:
        pairs = {}
        for sub in getattr(font["kern"], "kernTables", []):
            for (left, right), v in getattr(sub, "kernTable", {}).items():
                for l in chars.get(left, []):
                    for r in chars.get(right, []):
                        pairs.setdefault(f"{l},{r}", int(v))
        if pairs:
            return [[{"pairs": pairs}]]
    return []


def _pair_subtable(st, chars: dict[str, list[int]]) -> dict:
    covered = st.Coverage.glyphs
    if st.Format == 1:
        pairs = {}
        for g, pair_set in zip(covered, st.PairSet):
            for rec in pair_set.PairValueRecord:
                v = _value(rec.Value1)
                for l in chars.get(g, []):
                    for r in chars.get(rec.SecondGlyph, []):
                        pairs.setdefault(f"{l},{r}", v)
        return {"pairs": pairs}
    left_classes = st.ClassDef1.classDefs if st.ClassDef1 else {}
    right_classes = st.ClassDef2.classDefs if st.ClassDef2 else {}
    left = {str(cp): left_classes.get(g, 0) for g in covered for cp in chars.get(g, [])}
    right = {str(cp): c for g, c in right_classes.items() for cp in chars.get(g, [])}
    values = [[_value(c2.Value1) for c2 in c1.Class2Record] for c1 in st.Class1Record]
    return {"left": left, "right": right, "values": values}


def kern(metrics: dict, left: str, right: str) -> int:
    """The kerning between two characters, in font units."""
    total = 0
    l, r = str(ord(left)), str(ord(right))
    for lookup in metrics["kern"]:
        for st in lookup:
            if "pairs" in st:
                v = st["pairs"].get(f"{l},{r}")
                if v is not None:
                    total += v
                    break
                continue
            c1 = st["left"].get(l)
            if c1 is None:
                continue
            c2 = st["right"].get(r, 0)
            row = st["values"][c1] if c1 < len(st["values"]) else None
            if row is not None and c2 < len(row):
                total += row[c2]
            break
    return total


def advance(metrics: dict, ch: str) -> int:
    return metrics["advances"].get(str(ord(ch)), metrics["missing"])
