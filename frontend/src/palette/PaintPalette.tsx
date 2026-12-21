// The palette window for painting, in two modes. "colour": one of the two paint colours, with a
// picker (a saturation/value square, a hue strip, hex, the Recent row, H/S/V sliders folded away). "gradient": the Fill tool's gradient
// stops, with the same presets, harmony and cosine tabs and stop list as a CPPN layer's palette.
// Both edit live; Apply or Enter applies, Cancel or Esc restores what was there.
import { useEffect, useRef, useState } from "react";
import { Button, Section, Slider, TextField } from "../components/controls";
import { CloseIcon, HarmonyIcon, RampIcon, WaveIcon } from "../components/icons";
import { helpAttrs } from "../kit/help";
import { KeyText } from "../kit/keyText";
import { useMovable } from "../kit/move";
import type { GradientStop } from "../protocol";
import { useApp } from "../state/store";
import { hsvToHex, parseHex } from "./colour";
import { followHsv, hueAt, hueStripCss, svAt, svSquareCss, type HSV } from "./picker";
import { CosineTab, HarmonyTab, PaletteBar, PresetsTab, RecentColours, Stops } from "./PaletteWindow";
import { paletteCss, type Palette } from "./palette";

export const MAX_STOPS = 16; // what the engine's fill takes

/** Stops as the engine takes them: at most MAX_STOPS. */
export const limitStops = (stops: GradientStop[]): GradientStop[] => stops.slice(0, MAX_STOPS);

function Shell({ title, name, tabs, onCancel, onUse, children, side, compact }: { title: string; name: string; tabs?: React.ReactNode; onCancel: () => void; onUse: () => void; children: React.ReactNode; side?: React.ReactNode; compact?: boolean }) {
  const win = useMovable(name);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCancel();
      else if (e.key === "Enter" && !(e.target instanceof HTMLInputElement)) onUse();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });
  const onScrimDown = (e: React.PointerEvent) => {
    if (e.target !== e.currentTarget) return;
    e.preventDefault();
    const swallow = (c: MouseEvent) => {
      c.stopPropagation();
      c.preventDefault();
    };
    window.addEventListener("click", swallow, { capture: true, once: true });
    window.setTimeout(() => window.removeEventListener("click", swallow, true), 400);
    onCancel();
  };
  return (
    <div className="scrim scrim-faint" onPointerDown={onScrimDown}>
      <div className={compact ? "pw pw-compact" : "pw"} role="dialog" aria-label={title} aria-modal="true" ref={win.ref} style={win.style}>
        <div className="pw-head" {...win.handle}>
          {title}
          {tabs}
          <button type="button" className="pw-x" aria-label="Close" onClick={onCancel} {...helpAttrs("Close", "Closes without applying.", "`Esc`")}>
            <CloseIcon />
          </button>
        </div>
        <div className="pw-body">
          <div className="pw-main">{children}</div>
          {side && <div className="pw-prev">{side}</div>}
        </div>
        <div className="pw-foot">
          <span className="pw-keys">
            <KeyText text="`Enter`: apply · `Esc`: cancel" />
          </span>
          <Button onClick={onCancel}>Cancel</Button>
          <Button kind="primary" onClick={onUse}>
            Apply
          </Button>
        </div>
      </div>
    </div>
  );
}

/** A pointer drag on a picker area: capture on press, the value under the pointer from the first pixel. */
function dragArea(at: (box: DOMRect, x: number, y: number) => void) {
  return {
    onPointerDown: (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      e.currentTarget.focus({ preventScroll: true });
      at(e.currentTarget.getBoundingClientRect(), e.clientX, e.clientY);
    },
    onPointerMove: (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) at(e.currentTarget.getBoundingClientRect(), e.clientX, e.clientY);
    },
  };
}

/** One of the paint colours: a saturation/value square, a hue strip, hex and the Recent row; the
 * H/S/V sliders are folded away. Every view reads the one brush colour. */
export function ColourWindow({ which, onClose }: { which: "colour" | "background"; onClose: () => void }) {
  const value = useApp((s) => s.brush[which]);
  const setBrush = useApp((s) => s.setBrush);
  const original = useRef(value);
  // the hue (and saturation) kept while the colour is grey or black, so dragging through them loses nothing
  const kept = useRef<HSV>([0, 0, 0]);
  kept.current = followHsv(kept.current, value);
  const [h, s, v] = kept.current;
  const put = (hh: number, ss: number, vv: number) => {
    kept.current = [hh, ss, vv];
    setBrush({ [which]: hsvToHex(hh, ss, vv) });
  };
  const cancel = () => {
    setBrush({ [which]: original.current });
    onClose();
  };
  const step = (e: React.KeyboardEvent, keys: Record<string, () => void>) => {
    const f = keys[e.key];
    if (!f) return;
    e.preventDefault();
    e.stopPropagation();
    f();
  };
  const d = (e: React.KeyboardEvent) => (e.shiftKey ? 0.1 : 0.01);
  return (
    <Shell title={which === "colour" ? "Foreground colour" : "Background colour"} name="paint-colour" onCancel={cancel} onUse={onClose} compact>
      <div
        className="cp-sv"
        role="slider"
        tabIndex={0}
        aria-label="Saturation and value"
        aria-valuetext={`S ${Math.round(s * 100)}%, V ${Math.round(v * 100)}%`}
        style={{ background: svSquareCss(h) }}
        {...dragArea((box, x, y) => put(h, ...svAt(box, x, y)))}
        onKeyDown={(e) =>
          step(e, {
            ArrowLeft: () => put(h, Math.max(0, s - d(e)), v),
            ArrowRight: () => put(h, Math.min(1, s + d(e)), v),
            ArrowDown: () => put(h, s, Math.max(0, v - d(e))),
            ArrowUp: () => put(h, s, Math.min(1, v + d(e))),
          })
        }
        {...helpAttrs("Saturation and value", "Across: saturation. Up: value.", "Drag · Arrows step, `Shift` for larger steps")}
      >
        <i className="cp-sv-mark" style={{ left: `${s * 100}%`, top: `${(1 - v) * 100}%`, background: value }} />
      </div>
      <div
        className="cp-hue"
        role="slider"
        tabIndex={0}
        aria-label="Hue"
        aria-valuemin={0}
        aria-valuemax={360}
        aria-valuenow={Math.round(h)}
        style={{ background: hueStripCss() }}
        {...dragArea((box, x) => put(hueAt(box, x), s, v))}
        onKeyDown={(e) =>
          step(e, {
            ArrowLeft: () => put(Math.max(0, h - (e.shiftKey ? 10 : 1)), s, v),
            ArrowRight: () => put(Math.min(360, h + (e.shiftKey ? 10 : 1)), s, v),
          })
        }
        {...helpAttrs("Hue", "The colour's hue, 0° to 360°.", "Drag · Arrows step, `Shift` for larger steps")}
      >
        <i className="cp-hue-mark" style={{ left: `${(h / 360) * 100}%`, background: hsvToHex(h, 1, 1) }} />
      </div>
      <div className="cp-row">
        <span className="cp-pair">
          <span className="cp-new" style={{ background: value }} {...helpAttrs("New", "The colour as it is now.")} />
          <button type="button" className="cp-old" aria-label="Original" style={{ background: original.current }} onClick={() => setBrush({ [which]: original.current })} {...helpAttrs("Original", "The colour when this window opened.", "Click restores it")} />
        </span>
        <TextField label="Hex" value={value} onCommit={(t) => { const hex = parseHex(t); if (hex) setBrush({ [which]: hex }); }} />
      </div>
      <RecentColours which={which} always />
      <Section title="HSV" folded>
        <Slider label="Hue" value={h} min={0} max={360} digits={0} suffix="°" onChange={(x) => put(x, s, v)} />
        <Slider label="Saturation" value={s} min={0} max={1} displayScale={100} digits={0} suffix="%" onChange={(x) => put(h, x, v)} />
        <Slider label="Value" value={v} min={0} max={1} displayScale={100} digits={0} suffix="%" onChange={(x) => put(h, s, x)} />
      </Section>
    </Shell>
  );
}

type Tab = "Presets" | "Harmony" | "Cosine";
const TAB_ICONS: Record<Tab, () => JSX.Element> = { Presets: RampIcon, Harmony: HarmonyIcon, Cosine: WaveIcon };

/** The Fill tool's gradient stops. They start as foreground to background; once edited they stay as made. */
export function GradientWindow({ onClose }: { onClose: () => void }) {
  const fill = useApp((s) => s.fill);
  const setFill = useApp((s) => s.setFill);
  const colour = useApp((s) => s.brush.colour);
  const background = useApp((s) => s.brush.background);
  const original = useRef(fill.stops);
  const [tab, setTab] = useState<Tab>("Presets");
  const stops: GradientStop[] = fill.stops ?? [[0, colour], [1, background]];
  const pal: Palette = { stops, loop: false, space: "rgb" };
  const change = (p: { gradient?: GradientStop[] }) => p.gradient && setFill({ stops: limitStops(p.gradient) });
  const cancel = () => {
    setFill({ stops: original.current });
    onClose();
  };
  return (
    <Shell
      title="Gradient"
      name="paint-gradient"
      onCancel={cancel}
      onUse={onClose}
      tabs={
        <div className="pw-tabs" role="tablist">
          {(Object.keys(TAB_ICONS) as Tab[]).map((t) => {
            const TabIcon = TAB_ICONS[t];
            return (
              <button key={t} type="button" role="tab" aria-selected={t === tab} onClick={() => setTab(t)}>
                <TabIcon />
                {t}
              </button>
            );
          })}
        </div>
      }
      side={
        <>
          <div className="pw-bar">
            <PaletteBar pal={pal} />
          </div>
          <Stops stops={stops} onChange={(gradient) => change({ gradient })} />
          <Button onClick={() => setFill({ stops: null })} help="Back to the foreground colour fading into the background.">
            Foreground → background
          </Button>
          <RecentColours />
        </>
      }
    >
      {tab === "Presets" && <PresetsTab pal={pal} onChange={change} />}
      {tab === "Harmony" && <HarmonyTab loop={false} stops={stops} onChange={change} />}
      {tab === "Cosine" && <CosineTab onChange={change} />}
    </Shell>
  );
}

/** A small strip showing the gradient the Fill tool will lay; click opens the gradient window. */
export function gradientCss(stops: GradientStop[]): string {
  return paletteCss({ stops, loop: false, space: "rgb" }, 24);
}
