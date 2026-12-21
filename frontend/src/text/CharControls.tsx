// The type settings: font, style, size, leading, tracking, colours, alignment, and the rarely
// used ones folded away. The same controls make the character bar over the canvas (Type tool)
// and the Type section of the Layer tab.
import { useEffect, useRef, useState, type ReactNode } from "react";
import { SIZE_RANGE } from "./sizes";
import type { StrokePosition, TextAlign, TextLayer, TextProps } from "../protocol";
import { helpAttrs, clickKeys } from "../kit/help";
import { useFold } from "../kit/fold";
import { newGestureId, useApp } from "../state/store";
import { Select, Slider } from "../components/controls";
import { AlignIcon, ChevronIcon, FaceStyleIcon, SnapBackIcon, StrokePositionIcon } from "../components/icons";
import { CHAR_ROWS, CHAR_SETTINGS } from "./charSettings";
import { closestStyle, cssFamily, faceFailed, loadFontList, readyFace, regularFace, rememberFont, resolveFace, searchFamilies, useFonts, type Family } from "./fonts";
import { FontTrial, stepFamily, type FontChoice } from "./fontTrial";
import { AUTO_LEADING } from "./layout";
import { TEXT_DEFAULTS } from "./model";

export type CharValues = Omit<TextProps, "text" | "box">;
export type CharChange = (props: Partial<TextProps>, gesture?: string) => void;
/** Show settings on the text for a moment, in the page only (null: as it is). */
export type CharTry = (props: Partial<TextProps> | null) => void;

/** A family's name drawn in its own regular face, loaded once it scrolls into view (with its
 * measurements, so hovering it shows it on the text at once). */
function FamilyName({ family }: { family: Family }) {
  const ref = useRef<HTMLSpanElement>(null);
  const { loaded } = useFonts();
  const face = regularFace(family.faces);
  useEffect(() => {
    const el = ref.current;
    if (!el || loaded.has(face.id) || typeof IntersectionObserver === "undefined") return;
    const seen = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        void readyFace(face.id);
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

/** The font family: a button showing it, opening a searchable list. Hovering a family previews it on
 * the text (drawn in the page only, so it is immediate); the arrow keys, a click or Enter apply one,
 * Escape goes back. Closed, the button stays armed (outlined) and the arrows step through the fonts,
 * as the blend-mode control does. */
export function FontPicker({ font, style, onChange, onTry }: { font: string; style: string; onChange: CharChange; onTry?: CharTry }) {
  const { list, families, recent } = useFonts();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [hi, setHi] = useState(0);
  const trial = useRef<FontTrial | null>(null);
  const onChangeNow = useRef(onChange);
  onChangeNow.current = onChange;
  const onTryNow = useRef(onTry);
  onTryNow.current = onTry;
  const pointer = useRef<[number, number]>([-1, -1]);
  const hovered = useRef<Family | null>(null);
  const run = useRef({ gesture: "", at: 0 });
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  useEffect(() => void loadFontList(), []);
  useEffect(() => () => trial.current?.leave(), []);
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
    trial.current?.settle(fam);
    rememberFont(fam.name);
    close();
    button.current?.focus();
  };
  const begin = () => {
    const gesture = newGestureId();
    // bound to the layer the menu opened on, so its preview is the one taken away
    const [apply, show] = [onChangeNow.current, onTryNow.current];
    trial.current = new FontTrial({ font, style }, (c) => apply(c, gesture), pick, (c) => show?.(c));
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
    if (!moved(e) || !trial.current) return;
    setHi(i);
    // the face and its measurements start loading now; the preview draws as soon as they are here.
    // A face the page cannot load is put on the text for the engine to draw.
    const t = trial.current;
    const fam = items[i];
    const choice = pick(fam, t.base);
    const face = list ? resolveFace(list, choice.font, choice.style).face : null;
    hovered.current = fam;
    t.hover(fam, !face || !faceFailed(face.id));
    if (face && !faceFailed(face.id))
      void readyFace(face.id).then(() => {
        if (faceFailed(face.id) && hovered.current === fam && trial.current === t) t.hover(fam, false);
      });
  };
  const leave = () => {
    hovered.current = null;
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
    <div className="font-picker" ref={root} data-keeps-focus>
      <button
        type="button"
        ref={button}
        className="font-pick"
        role="combobox"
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
        {...helpAttrs("Font", resolved.exact ? "The typeface." : `${font} ${style} is not installed: drawn in ${resolved.face?.family ?? "another font"} ${resolved.face?.style ?? ""}.`, "Click to choose, hover or `↑` `↓` to try · `↑` `↓` steps when closed · Right-click resets")}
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
      {...helpAttrs(name, help, "Click to choose · Right-click resets")}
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

/** B, I, U, sub, super and all-caps toggles. Sub and super exclude each other. Right-click clears all six. */
function FaceStyleButtons({ v, onChange }: { v: CharValues; onChange: CharChange }) {
  const on = (k: (typeof FACE_STYLES)[number]["key"]) => (k === "sub" || k === "super" ? v.script === k : v[k]);
  return (
    <div
      className="style-buttons"
      role="group"
      aria-label="Forced styles"
      onContextMenu={(e) => {
        e.preventDefault();
        if (v.bold || v.italic || v.underline || v.caps || v.script !== "none") onChange({ bold: false, italic: false, underline: false, caps: false, script: "none" });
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
          {...helpAttrs(b.label, b.help, "Click to toggle · Right-click clears all")}
        >
          <FaceStyleIcon style={b.key} />
        </button>
      ))}
      <button type="button" className="icon-button" aria-pressed={v.caps} aria-label="All caps" data-active={v.caps || undefined} onClick={() => onChange({ caps: !v.caps })} {...helpAttrs("All caps", CHAR_SETTINGS.caps.help, "Click to toggle · Right-click clears all")}>
        {CHAR_SETTINGS.caps.icon}
      </button>
    </div>
  );
}

/** Where the outline sits: three small icon buttons. */
function StrokePositionButtons({ at, onChange }: { at: StrokePosition; onChange: CharChange }) {
  return (
    <div
      className="align-buttons"
      role="radiogroup"
      aria-label="Stroke position"
      onContextMenu={(e) => {
        e.preventDefault();
        if (at !== "outside") onChange({ stroke_position: "outside" });
      }}
    >
      {STROKE_AT.map((p) => (
        <button key={p.value} type="button" role="radio" className="icon-button" aria-checked={at === p.value} aria-label={p.label} data-active={at === p.value || undefined} onClick={() => onChange({ stroke_position: p.value })} {...helpAttrs(p.label, p.help, clickKeys({ reset: true }))}>
          <StrokePositionIcon at={p.value} />
        </button>
      ))}
    </div>
  );
}

const STROKE_AT: { value: StrokePosition; label: string; help: string }[] = [
  { value: "outside", label: "Stroke outside", help: "The outline sits outside the letters' edge." },
  { value: "center", label: "Stroke centre", help: "The outline sits across the letters' edge." },
  { value: "inside", label: "Stroke inside", help: "The outline sits inside the letters' edge." },
];

/** Kerning, in its grid cell: the icon and Metrics or Off; a click toggles it. */
function KerningCell({ on, onChange }: { on: boolean; onChange: CharChange }) {
  const k = CHAR_SETTINGS.kerning;
  return (
    <button
      type="button"
      className="char-cell"
      aria-pressed={on}
      aria-label={k.label}
      onClick={() => onChange({ kerning: !on })}
      onContextMenu={(e) => {
        e.preventDefault();
        if (!on) onChange({ kerning: true });
      }}
      {...helpAttrs(k.label, k.help, clickKeys({ reset: true }))}
    >
      {k.icon}
      <span className="char-cell-value">{on ? "Metrics" : "Off"}</span>
    </button>
  );
}

/** Puts every type setting back to its default; the text, its box and its transform stay. */
export function ResetCharButton({ onReset }: { onReset: () => void }) {
  return (
    <button type="button" className="icon-button" aria-label="Reset type" onClick={onReset} {...helpAttrs("Reset type", "Every type setting back to its default. The text, box and transform stay.")}>
      <SnapBackIcon />
    </button>
  );
}

/** Every type setting. `bar`: one row over the canvas with the rare ones folded under More;
 * otherwise the Layer tab's grid, two icon-labelled settings to a row. */
export function CharControls({ values: v, onChange, onTry, onReset, bar }: { values: CharValues; onChange: CharChange; onTry?: CharTry; onReset?: () => void; bar?: boolean }) {
  const [more, toggleMore] = useFold("Type more", true);
  const autoLeading = v.size * AUTO_LEADING;
  const S = CHAR_SETTINGS;
  const meter = (k: keyof typeof CHAR_SETTINGS) => ({ icon: S[k].icon, label: S[k].label, help: S[k].help });
  const cells: Record<(typeof CHAR_ROWS)[number][number], ReactNode> = {
    size: <Slider {...meter("size")} value={v.size} min={SIZE_RANGE[0]} max={SIZE_RANGE[1]} log scrubStep={1} digits={1} suffix=" pt" resetTo={TEXT_DEFAULTS.size} onChange={(x, g) => onChange({ size: tenth(x) }, g)} />,
    leading: (
      <Slider
        {...meter("leading")}
        value={v.leading ?? autoLeading}
        min={0.5}
        max={2000}
        log
        digits={1}
        suffix={v.leading === null ? " auto" : " pt"}
        resetTo={autoLeading}
        onChange={(x, g) => onChange({ leading: Math.abs(x - autoLeading) < 1e-9 ? null : tenth(x) }, g)}
      />
    ),
    tracking: <Slider {...meter("tracking")} value={v.tracking} min={-200} max={1000} digits={0} resetTo={0} onChange={(x, g) => onChange({ tracking: Math.round(x) }, g)} />,
    kerning: <KerningCell on={v.kerning} onChange={onChange} />,
    vscale: <Slider {...meter("vscale")} value={v.vscale} min={0.1} max={5} log displayScale={100} digits={0} suffix="%" resetTo={1} onChange={(x, g) => onChange({ vscale: x }, g)} />,
    hscale: <Slider {...meter("hscale")} value={v.hscale} min={0.1} max={5} log displayScale={100} digits={0} suffix="%" resetTo={1} onChange={(x, g) => onChange({ hscale: x }, g)} />,
    baseline: <Slider {...meter("baseline")} value={v.baseline} min={-500} max={500} digits={1} suffix=" pt" resetTo={0} onChange={(x, g) => onChange({ baseline: x }, g)} />,
    stroke_width: <Slider {...meter("stroke_width")} value={v.stroke_width} min={0} max={200} digits={1} suffix=" px" resetTo={0} onChange={(x, g) => onChange({ stroke_width: x }, g)} />,
  };
  const fill = <Swatch name="Colour" help="The colour of the letters." value={v.color} resetTo={TEXT_DEFAULTS.color} onChange={(c, g) => onChange({ color: c }, g)} />;
  const stroke = <Swatch name="Stroke colour" help="The colour of the outline." value={v.stroke_color} resetTo={TEXT_DEFAULTS.stroke_color} onChange={(c, g) => onChange({ stroke_color: c }, g)} />;
  const colours = (
    <span className="text-colours">
      {fill}
      {stroke}
    </span>
  );
  const align = <AlignButtons align={v.align} onChange={onChange} />;
  const faces = <FaceStyleButtons v={v} onChange={onChange} />;
  const strokeAt = <StrokePositionButtons at={v.stroke_position} onChange={onChange} />;
  const font = <FontPicker font={v.font} style={v.style} onChange={onChange} onTry={onTry} />;
  const style = <StylePicker font={v.font} style={v.style} onChange={onChange} />;

  if (bar) {
    return (
      <>
        {font}
        {style}
        {cells.size}
        {cells.leading}
        {cells.tracking}
        {colours}
        {align}
        {faces}
        {onReset && <ResetCharButton onReset={onReset} />}
        <button type="button" className="brush-more" aria-expanded={more} onClick={toggleMore} {...helpAttrs("More", "Scale, baseline shift, kerning and the stroke.")}>
          More <ChevronIcon up={more} />
        </button>
        {more && (
          <div className="brush-more-row char-more">
            {cells.vscale}
            {cells.hscale}
            {cells.baseline}
            {cells.kerning}
            {cells.stroke_width}
            {strokeAt}
          </div>
        )}
      </>
    );
  }
  return (
    <div className="type-settings">
      <div className="type-font-row">
        {font}
        {style}
      </div>
      <div className="char-grid">{CHAR_ROWS.flat().map((k) => <div key={k}>{cells[k]}</div>)}</div>
      <div className="type-row">
        {colours}
        {strokeAt}
        {align}
      </div>
      <div className="type-row">{faces}</div>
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
