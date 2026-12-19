// Where each character of a text layer goes, in text pixels (the layer's own frame at scale 1: one
// unit is one canvas pixel, y down). The same rules as the engine's src/cppn_studio/text/layout.py,
// and tests/fixtures/text_layout_cases.json holds both to the same answers, so the preview puts
// every glyph where the engine draws it. Text is indexed by code point, as Python indexes it.

import type { TextProps } from "../protocol";

/** A face's metrics, as /api/fonts/{id}/metrics sends them (src/cppn_studio/text/metrics.py). */
export type Metrics = {
  upm: number;
  ascender: number;
  descender: number;
  lineGap: number;
  capHeight: number;
  xHeight: number;
  missing: number;
  advances: Record<string, number>;
  kern: KernSubtable[][];
  /** Optional: the underline, and OS/2's sub- and superscript size and lift (font units). */
  underlinePosition?: number;
  underlineThickness?: number;
  subscriptSize?: number;
  subscriptOffset?: number;
  superscriptSize?: number;
  superscriptOffset?: number;
};
export type KernSubtable = { pairs: Record<string, number> } | { left: Record<string, number>; right: Record<string, number>; values: number[][] };

export type Glyph = { index: number; ch: string; x: number; y: number; advance: number };
export type Line = { start: number; end: number; y: number; x: number; width: number; carets: number[]; visible: boolean };
export type Layout = {
  glyphs: Glyph[];
  lines: Line[];
  size: number;
  ascent: number;
  descent: number;
  bounds: [number, number, number, number];
  /** A paragraph box too short for its text: some lines are hidden (they stay in the text). */
  overflow: boolean;
  /** The box height that shows every line. */
  fit: number;
  /** Underlines: x0, x1, top, bottom. */
  rules: [number, number, number, number][];
};

export type LayoutOptions = {
  size: number;
  leading?: number | null;
  tracking?: number;
  kerning?: boolean;
  align?: string;
  hscale?: number;
  vscale?: number;
  baseline?: number;
  caps?: boolean;
  underline?: boolean;
  script?: string;
  box?: [number, number] | null;
};

export const AUTO_LEADING = 1.2;

export const pixels = (pt: number, dpi: number) => (pt * dpi) / 72;

export function upper(ch: string): string {
  const u = ch.toUpperCase();
  return Array.from(u).length === 1 ? u : ch;
}

export function advanceOf(m: Metrics, ch: string): number {
  return m.advances[String(ch.codePointAt(0))] ?? m.missing;
}

/** The kerning between two characters, in font units. */
export function kernOf(m: Metrics, left: string, right: string): number {
  let total = 0;
  const l = String(left.codePointAt(0));
  const r = String(right.codePointAt(0));
  for (const lookup of m.kern) {
    for (const st of lookup) {
      if ("pairs" in st) {
        const v = st.pairs[`${l},${r}`];
        if (v !== undefined) {
          total += v;
          break;
        }
        continue;
      }
      const c1 = st.left[l];
      if (c1 === undefined) continue;
      const c2 = st.right[r] ?? 0;
      const row = c1 < st.values.length ? st.values[c1] : undefined;
      if (row !== undefined && c2 < row.length) total += row[c2];
      break;
    }
  }
  return total;
}

export function layout(text: string, m: Metrics, dpi: number, o: LayoutOptions): Layout {
  const hscale = o.hscale ?? 1;
  const vscale = o.vscale ?? 1;
  const kerning = o.kerning ?? true;
  const align = o.align ?? "left";
  const box = o.box ?? null;
  const basePx = pixels(o.size, dpi);
  const lead = pixels(o.leading ?? o.size * AUTO_LEADING, dpi);
  let grow = 1;
  let rise = 0; // a sub- or superscript: the size it is drawn at, and its lift in ems
  if (o.script === "sub" || o.script === "super") {
    const sub = o.script === "sub";
    grow = Math.min(0.9, Math.max(0.4, (sub ? m.subscriptSize : m.superscriptSize) ?? m.upm * 0.65) / m.upm);
    rise = ((sub ? m.subscriptOffset : m.superscriptOffset) ?? m.upm * (sub ? 0.14 : 0.33)) / m.upm;
    if (sub) rise = -rise;
  }
  const sizePx = basePx * grow;
  const k = sizePx / m.upm;
  const track = ((o.tracking ?? 0) / 1000) * sizePx;
  const shift = pixels(o.baseline ?? 0, dpi) + rise * basePx * vscale;
  const ascent = m.ascender * k * vscale;
  const descent = -m.descender * k * vscale;
  const source = Array.from(text);
  const chars = o.caps ? source.map(upper) : source;
  const adv = chars.map((c) => advanceOf(m, c) * k * hscale);
  const width = box ? box[0] : null;

  const place = (start: number, end: number): number[] => {
    const xs: number[] = [];
    let pen = 0;
    for (let i = start; i < end; i++) {
      if (i > start && kerning) pen += kernOf(m, chars[i - 1], chars[i]) * k * hscale;
      xs.push(pen);
      pen += adv[i] + track;
    }
    return xs;
  };

  const spans: [number, number, boolean][] = [];
  let a = 0;
  for (;;) {
    let b = source.indexOf("\n", a);
    if (b < 0) b = source.length;
    spans.push(...breakLines(chars, adv, a, b, width, place));
    if (b === source.length) break;
    a = b + 1;
  }

  const glyphs: Glyph[] = [];
  const lines: Line[] = [];
  const rules: [number, number, number, number][] = [];
  const thick = (m.underlineThickness ?? m.upm * 0.05) * k * vscale;
  const drop = -(m.underlinePosition ?? -m.upm * 0.1) * k * vscale;
  spans.forEach(([start, end, last], n) => {
    const xs = place(start, end);
    let ink = end;
    while (ink > start && chars[ink - 1] === " ") ink--;
    let w = ink > start ? xs[ink - 1 - start] + adv[ink - 1] : 0;
    if (align === "justify" && width !== null && !last) {
      const gaps = chars.slice(start, ink).filter((c) => c === " ").length;
      if (gaps) {
        const extra = (width - w) / gaps;
        let added = 0;
        for (let i = start; i < end; i++) {
          xs[i - start] += added;
          if (chars[i] === " " && i < ink) added += extra;
        }
        w = width;
      }
    }
    let x0: number;
    if (width === null) x0 = align === "center" ? -w / 2 : align === "right" ? -w : 0;
    else x0 = align === "center" ? (width - w) / 2 : align === "right" ? width - w : 0;
    const y = (box ? ascent : 0) + n * lead;
    const carets = xs.map((x) => x0 + x);
    carets.push(x0 + (end > start ? xs[xs.length - 1] + adv[end - 1] : 0));
    const visible = box === null || y + descent <= box[1] + 1e-6;
    lines.push({ start, end, y, x: x0, width: w, carets, visible });
    if (visible) for (let i = start; i < end; i++) glyphs.push({ index: i, ch: chars[i], x: x0 + xs[i - start], y: y - shift, advance: adv[i] });
    if (visible && o.underline && w > 0) {
      const mid = y - shift + drop;
      rules.push([x0, x0 + w, mid - thick / 2, mid + thick / 2]);
    }
  });

  let bounds: [number, number, number, number];
  if (box) bounds = [0, 0, box[0], box[1]];
  else {
    const x0 = Math.min(...lines.map((l) => l.x));
    const x1 = Math.max(...lines.map((l) => l.x + l.width));
    bounds = [x0, -ascent - Math.max(shift, 0), x1, lines[lines.length - 1].y + descent - Math.min(shift, 0)];
  }
  const overflow = lines.some((l) => !l.visible);
  const fit = lines[lines.length - 1].y - lines[0].y + ascent + descent;
  return { glyphs, lines, size: sizePx, ascent, descent, bounds, overflow, fit, rules };
}

function breakLines(chars: string[], adv: number[], a: number, b: number, width: number | null, place: (s: number, e: number) => number[]): [number, number, boolean][] {
  if (width === null || b - a <= 1) return [[a, b, true]];
  const out: [number, number, boolean][] = [];
  let start = a;
  for (;;) {
    const xs = place(start, b);
    let cut: number | null = null;
    for (let i = start + 1; i < b; i++) {
      if (chars[i] === " " || xs[i - start] + adv[i] <= width) continue;
      let opening: number | null = null;
      for (let p = i; p > start; p--) {
        if (chars[p - 1] === " " && chars[p] !== " ") {
          opening = p;
          break;
        }
      }
      cut = opening ?? i;
      break;
    }
    if (cut === null) {
      out.push([start, b, true]);
      return out;
    }
    out.push([start, cut, false]);
    start = cut;
  }
}

/** A text layer's layout. */
export function layoutText(t: Pick<TextProps, "text" | "size" | "leading" | "tracking" | "kerning" | "align" | "hscale" | "vscale" | "baseline" | "caps" | "underline" | "script" | "box">, m: Metrics, dpi: number): Layout {
  return layout(t.text, m, dpi, t);
}
