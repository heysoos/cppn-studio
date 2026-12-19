// The type settings: font, style, size, leading, tracking, colours, alignment, and the rarely
// used ones folded away. The same controls make the character bar over the canvas (Type tool)
// and the Type section of the Layer tab.
import { useEffect, useRef, useState } from "react";
import { SIZE_RANGE, SIZE_TRAVEL } from "./sizes";
import type { TextAlign, TextLayer, TextProps } from "../protocol";
import { helpAttrs, clickKeys } from "../kit/help";
import { useFold } from "../kit/fold";
import { newGestureId, useApp } from "../state/store";
import { Segmented, Select, Slider, Toggle } from "../components/controls";
import { AlignIcon, FaceStyleIcon } from "../components/icons";
import { closestStyle, cssFamily, loadFace, loadFontList, regularFace, rememberFont, resolveFace, searchFamilies, useFonts, type Family } from "./fonts";
import { FontTrial, stepFamily, type FontChoice } from "./fontTrial";
import { AUTO_LEADING } from "./layout";
import { TEXT_DEFAULTS } from "./model";

export type CharValues = Omit<TextProps, "text" | "box">;
export type CharChange = (props: Partial<TextProps>, gesture?: string) => void;

/** A family's name drawn in its own regular face, loaded once it scrolls into view. */
function FamilyName({ family }: { family: Family }) {
  const ref = useRef<HTMLSpanElement>(null);
  const { loaded } = useFonts();
  const face = regularFace(family.faces);
  useEffect(() => {
    const el = ref.current;
    if (!el || loaded.has(face.id) || typeof IntersectionObserver === "undefined") return;
    const seen = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        void loadFace(face.id);
        seen.disconnect();
      }
    });
    seen.observe(el);
    return () => seen.disconnect();
  }, [face.id, loaded]);
  return (
    <span ref={ref} className="font-name" style={loaded.has(face.id) ? { fontFamily: `"${cssFamily(face.id)}"` } : undefined}>
      {family.name}
    </span>
  );
}

/** How long a pause ends a run of arrow presses on the closed font button: one undo step per run. */
const STEP_RUN_MS = 1000;
/** A hovered font is shown once the pointer has rested on it this long, so sweeping down the list is cheap. */
const HOVER_MS = 60;

/** The font family: a button showing it, opening a searchable list. Hovering a family, or the arrow
 * keys, try it on the text; the click, Enter, or closing the list keeps what is shown, Escape goes
 * back. With the list closed the button keeps focus, and the arrows step to the previous and next. */
export function FontPicker({ font, style, onChange }: { font: string; style: string; onChange: CharChange }) {
  const { list, families, recent } = useFonts();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [hi, setHi] = useState(0);
  const trial = useRef<FontTrial | null>(null);
  const onChangeNow = useRef(onChange);
  onChangeNow.current = onChange;
  const hoverTimer = useRef<number | undefined>(undefined);
  const pointer = useRef<[number, number]>([-1, -1]);
  const run = useRef({ gesture: "", at: 0 });
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  useEffect(() => void loadFontList(), []);
  useEffect(() => () => window.clearTimeout(hoverTimer.current), []);
  const resolved = list ? resolveFace(list, font, style) : { face: null, exact: true };
  const family = families.find((f) => f.name.toLowerCase() === font.toLowerCase());
  const matches = query ? searchFamilies(families, query) : families;
  const recentFams = query ? [] : recent.map((n) => families.find((f) => f.name === n)).filter((f): f is Family => !!f);
  const items = [...recentFams, ...matches];
  const pick = (fam: Family, from: FontChoice): FontChoice => {
    const have = list ? resolveFace(list, from.font, from.style).face : null;
    return { font: fam.name, style: closestStyle(fam.faces, have).style };
  };

  const close = () => {
    window.clearTimeout(hoverTimer.current);
    setOpen(false);
    setQuery("");
    trial.current = null;
  };
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) {
        trial.current?.leave();
        close();
      }
    };
    window.addEventListener("pointerdown", away);
    return () => window.removeEventListener("pointerdown", away);
  }, [open]);
  useEffect(() => {
    listRef.current?.querySelector(`[data-index="${hi}"]`)?.scrollIntoView({ block: "nearest" });
  }, [hi, open]);

  const choose = (fam: Family) => {
    window.clearTimeout(hoverTimer.current);
    trial.current?.settle(fam);
    rememberFont(fam.name);
    close();
    button.current?.focus();
  };
  const begin = () => {
    const gesture = newGestureId();
    trial.current = new FontTrial({ font, style }, (c) => onChangeNow.current(c, gesture), pick);
    const at = Math.max(0, families.findIndex((f) => f.name === family?.name));
    setHi(recent.length && family && recent.includes(family.name) ? recent.indexOf(family.name) : recentFams.length + at);
    setOpen(true);
  };
  // the pointer, not a list scrolling under it, is what tries a font
  const moved = (e: React.PointerEvent) => {
    const [x, y] = pointer.current;
    pointer.current = [e.clientX, e.clientY];
    return x !== e.clientX || y !== e.clientY;
  };
  const hover = (e: React.PointerEvent, i: number) => {
    if (!moved(e)) return;
    setHi(i);
    window.clearTimeout(hoverTimer.current);
    hoverTimer.current = window.setTimeout(() => trial.current?.hover(items[i]), HOVER_MS);
  };
  const leave = () => {
    window.clearTimeout(hoverTimer.current);
    trial.current?.leave();
  };
  const step = (dir: 1 | -1) => {
    const next = stepFamily(families, font, dir);
    if (!next || next.name === family?.name) return;
    const now = Date.now();
    if (now - run.current.at > STEP_RUN_MS) run.current.gesture = newGestureId();
    run.current.at = now;
    onChange(pick(next, { font, style }), run.current.gesture);
  };

  return (
    <div className="font-picker" ref={root}>
      <button
        type="button"
        ref={button}
        className="font-pick"
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => (open ? close() : begin())}
        onKeyDown={(e) => {
          if (open || (e.key !== "ArrowDown" && e.key !== "ArrowUp")) return;
          e.preventDefault();
          e.stopPropagation();
          step(e.key === "ArrowDown" ? 1 : -1);
        }}
        onContextMenu={(e) => {
          e.preventDefault();
          onChange({ font: TEXT_DEFAULTS.font, style: TEXT_DEFAULTS.style });
        }}
        {...helpAttrs("Font", resolved.exact ? "The typeface." : `${font} ${style} is not installed: drawn in ${resolved.face?.family ?? "another font"} ${resolved.face?.style ?? ""}.`, "Click to choose, hover or ↑↓ to try · ↑↓ steps when closed · right-click resets")}
      >
        {family ? <FamilyName family={family} /> : <span className="font-name">{font}</span>}
        {!resolved.exact && <span className="font-missing">missing</span>}
        <span className="font-chev">▾</span>
      </button>
      {open && (
        <div className="font-menu" role="dialog" aria-label="Fonts">
          <input
            className="text font-search"
            autoFocus
            placeholder="Search fonts"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setHi(0);
            }}
            onKeyDown={(e) => {
              e.stopPropagation();
              if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                e.preventDefault();
                window.clearTimeout(hoverTimer.current);
                const next = Math.min(items.length - 1, Math.max(0, hi + (e.key === "ArrowDown" ? 1 : -1)));
                setHi(next);
                if (items[next]) trial.current?.settle(items[next]);
              } else if (e.key === "Enter") {
                if (items[hi]) choose(items[hi]);
              } else if (e.key === "Escape") {
                trial.current?.cancel(); // back where it began: no undo step
                close();
                button.current?.focus();
              }
            }}
          />
          <ul className="font-list" role="listbox" ref={listRef} onPointerLeave={leave}>
            {recentFams.length > 0 && <li className="font-group">Recent</li>}
            {items.map((fam, i) => (
              <li key={`${i < recentFams.length ? "r" : "a"}-${fam.name}`} role="option" aria-selected={i === hi} data-index={i}>
                <button type="button" className="font-item" data-current={fam.name === family?.name || undefined} onClick={() => choose(fam)} onPointerMove={(e) => hover(e, i)}>
                  <FamilyName family={fam} />
                </button>
                {i === recentFams.length - 1 && <hr className="font-rule" />}
              </li>
            ))}
            {!items.length && <li className="font-group">{list ? "No font matches" : "Reading fonts…"}</li>}
          </ul>
        </div>
      )}
    </div>
  );
}

function StylePicker({ font, style, onChange }: { font: string; style: string; onChange: CharChange }) {
  const { families } = useFonts();
  const family = families.find((f) => f.name.toLowerCase() === font.toLowerCase());
  const styles = family ? family.faces.map((f) => f.style) : [style];
  if (!styles.includes(style)) styles.unshift(style);
  return (
    <span
      className="font-style"
      {...helpAttrs("Style", "The weight and slant of the family.", clickKeys({ reset: true }))}
      onContextMenu={(e) => {
        e.preventDefault();
        const plain = family ? regularFace(family.faces).style : TEXT_DEFAULTS.style;
        if (plain !== style) onChange({ style: plain });
      }}
    >
      <Select value={style} options={styles.map((s) => ({ value: s, label: s }))} onChange={(s) => onChange({ style: s })} />
    </span>
  );
}

/** Points to a tenth, as the field shows them. */
const tenth = (x: number) => Math.max(0.1, Math.round(x * 10) / 10);

/** A colour swatch; one pick (however long the picker is dragged) is one undo step. */
function Swatch({ name, help, value, resetTo, onChange }: { name: string; help: string; value: string; resetTo: string; onChange: (value: string, gesture?: string) => void }) {
  const gesture = useRef("");
  return (
    <label
      className="colour-swatch text-swatch"
      style={{ background: value.slice(0, 7) }}
      {...helpAttrs(name, help, "Click to choose · right-click resets")}
      onContextMenu={(e) => {
        e.preventDefault();
        if (value !== resetTo) onChange(resetTo);
      }}
    >
      <input type="color" aria-label={name} value={value.slice(0, 7)} onFocus={() => (gesture.current = newGestureId())} onClick={() => (gesture.current = newGestureId())} onChange={(e) => onChange(e.target.value, gesture.current)} />
    </label>
  );
}

const ALIGNS: { value: TextAlign; label: string; help: string }[] = [
  { value: "left", label: "Left", help: "Lines start at the left." },
  { value: "center", label: "Centre", help: "Lines centred." },
  { value: "right", label: "Right", help: "Lines end at the right." },
  { value: "justify", label: "Justify", help: "Paragraph lines spread to both edges; the last line starts at the left." },
];

function AlignButtons({ align, onChange }: { align: TextAlign; onChange: CharChange }) {
  return (
    <div
      className="align-buttons"
      role="radiogroup"
      aria-label="Align"
      onContextMenu={(e) => {
        e.preventDefault();
        if (align !== "left") onChange({ align: "left" });
      }}
    >
      {ALIGNS.map((a) => (
        <button key={a.value} type="button" role="radio" className="icon-button" aria-checked={align === a.value} aria-label={a.label} data-active={align === a.value || undefined} onClick={() => onChange({ align: a.value })} {...helpAttrs(a.label, a.help, clickKeys({ reset: true }))}>
          <AlignIcon align={a.value} />
        </button>
      ))}
    </div>
  );
}

const FACE_STYLES = [
  { key: "bold", label: "Bold", help: "Thickens the letters of any font, whether or not it has a bold of its own." },
  { key: "italic", label: "Italic", help: "Leans the letters 12° to the right, for any font." },
  { key: "underline", label: "Underline", help: "A line under each line of text, at the font's own underline position." },
  { key: "sub", label: "Subscript", help: "Smaller letters set below the line." },
  { key: "super", label: "Superscript", help: "Smaller letters raised above the line." },
] as const;

/** B, I, U, sub and super toggles. Sub and super exclude each other. Right-click clears all five. */
function FaceStyleButtons({ v, onChange }: { v: CharValues; onChange: CharChange }) {
  const on = (k: (typeof FACE_STYLES)[number]["key"]) => (k === "sub" || k === "super" ? v.script === k : v[k]);
  return (
    <div
      className="style-buttons"
      role="group"
      aria-label="Forced styles"
      onContextMenu={(e) => {
        e.preventDefault();
        if (v.bold || v.italic || v.underline || v.script !== "none") onChange({ bold: false, italic: false, underline: false, script: "none" });
      }}
    >
      {FACE_STYLES.map((b) => (
        <button
          key={b.key}
          type="button"
          className="icon-button"
          aria-pressed={on(b.key)}
          aria-label={b.label}
          data-active={on(b.key) || undefined}
          onClick={() => onChange(b.key === "sub" || b.key === "super" ? { script: v.script === b.key ? "none" : b.key } : { [b.key]: !v[b.key] })}
          {...helpAttrs(b.label, b.help, "Click to toggle · right-click clears all")}
        >
          <FaceStyleIcon style={b.key} />
        </button>
      ))}
    </div>
  );
}

/** Every type setting. `bar`: laid out in one row with the rare ones folded; otherwise stacked. */
export function CharControls({ values: v, onChange, bar }: { values: CharValues; onChange: CharChange; bar?: boolean }) {
  const [more, toggleMore] = useFold("Type more", true);
  const autoLeading = v.size * AUTO_LEADING;
  const size = <Slider label="Size" value={v.size} min={SIZE_RANGE[0]} max={SIZE_RANGE[1]} travel={SIZE_TRAVEL} log digits={1} suffix=" pt" resetTo={TEXT_DEFAULTS.size} help="Type size in points, at the canvas's dpi." onChange={(x, g) => onChange({ size: tenth(x) }, g)} />;
  const leading = (
    <Slider
      label={v.leading === null ? "Leading auto" : "Leading"}
      value={v.leading ?? autoLeading}
      min={0.5}
      max={2000}
      travel={SIZE_TRAVEL}
      log
      digits={1}
      suffix=" pt"
      resetTo={autoLeading}
      help="Space from one baseline to the next. Auto is 120% of the size."
      onChange={(x, g) => onChange({ leading: Math.abs(x - autoLeading) < 1e-9 ? null : tenth(x) }, g)}
    />
  );
  const tracking = <Slider label="Tracking" value={v.tracking} min={-200} max={1000} digits={0} resetTo={0} help="Space added between all letters, in thousandths of an em." onChange={(x, g) => onChange({ tracking: Math.round(x) }, g)} />;
  const fill = <Swatch name="Colour" help="The colour of the letters." value={v.color} resetTo={TEXT_DEFAULTS.color} onChange={(c, g) => onChange({ color: c }, g)} />;
  const stroke = <Swatch name="Stroke colour" help="The colour of the outline." value={v.stroke_color} resetTo={TEXT_DEFAULTS.stroke_color} onChange={(c, g) => onChange({ stroke_color: c }, g)} />;
  const strokeWidth = <Slider label="Stroke" value={v.stroke_width} min={0} max={200} digits={1} suffix=" px" resetTo={0} help="Outline width in canvas pixels; 0 draws none." onChange={(x, g) => onChange({ stroke_width: x }, g)} />;
  const align = <AlignButtons align={v.align} onChange={onChange} />;
  const faces = <FaceStyleButtons v={v} onChange={onChange} />;
  const rare = (
    <>
      <Slider label="H scale" value={v.hscale} min={0.1} max={5} log displayScale={100} digits={0} suffix="%" resetTo={1} help="Stretches the letters across." onChange={(x, g) => onChange({ hscale: x }, g)} />
      <Slider label="V scale" value={v.vscale} min={0.1} max={5} log displayScale={100} digits={0} suffix="%" resetTo={1} help="Stretches the letters up and down." onChange={(x, g) => onChange({ vscale: x }, g)} />
      <Slider label="Baseline" value={v.baseline} min={-500} max={500} digits={1} suffix=" pt" resetTo={0} help="Raises (or with a negative value, lowers) the letters off their line." onChange={(x, g) => onChange({ baseline: x }, g)} />
      <Segmented label={bar ? undefined : "Stroke at"} value={v.stroke_position} resetTo="outside" help="Where the outline sits on the edge of the letters." options={[{ value: "outside", label: "Out" }, { value: "center", label: "Centre" }, { value: "inside", label: "In" }]} onChange={(p) => onChange({ stroke_position: p })} />
      <Toggle label="Kerning" checked={v.kerning} resetTo={true} help="Spaces letter pairs as the font says (AV, To…)." onChange={(k) => onChange({ kerning: k })} />
      <Toggle label="All caps" checked={v.caps} resetTo={false} help="Shows the text in capitals; what you typed is kept." onChange={(c) => onChange({ caps: c })} />
    </>
  );

  if (bar) {
    return (
      <>
        <FontPicker font={v.font} style={v.style} onChange={onChange} />
        <StylePicker font={v.font} style={v.style} onChange={onChange} />
        {size}
        {leading}
        {tracking}
        <span className="text-colours">
          {fill}
          {stroke}
        </span>
        {strokeWidth}
        {align}
        {faces}
        <button type="button" className="brush-more" aria-expanded={more} onClick={toggleMore} {...helpAttrs("More", "Scale, baseline shift, stroke position, kerning and all caps.")}>
          More {more ? "▴" : "▾"}
        </button>
        {more && <div className="brush-more-row">{rare}</div>}
      </>
    );
  }
  return (
    <div className="type-settings">
      <div className="type-font-row">
        <FontPicker font={v.font} style={v.style} onChange={onChange} />
        <StylePicker font={v.font} style={v.style} onChange={onChange} />
      </div>
      {size}
      {leading}
      {tracking}
      <div className="type-row">
        <span className="text-colours">
          {fill}
          {stroke}
        </span>
        {align}
      </div>
      <div className="type-row">{faces}</div>
      {strokeWidth}
      {rare}
    </div>
  );
}

export const charValues = (layer: TextLayer): CharValues => {
  const { text: _t, box: _b, ...rest } = { ...TEXT_DEFAULTS, ...pick(layer) };
  return rest;
};
function pick(layer: TextLayer): TextProps {
  const out = {} as Record<string, unknown>;
  for (const key of Object.keys(TEXT_DEFAULTS)) out[key] = (layer as unknown as Record<string, unknown>)[key];
  return out as TextProps;
}

/** The values new text starts with when no text layer is selected. */
export function useDefaultValues(defaults: Partial<CharValues>): CharValues {
  const colour = useApp((s) => s.brush.colour);
  const { text: _t, box: _b, ...base } = TEXT_DEFAULTS;
  return { ...base, color: colour, ...defaults };
}
