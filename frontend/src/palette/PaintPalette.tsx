// The palette window for painting, in two modes. "colour": one of the two paint colours, with a
// picker (hue, saturation, value, hex) and the Recent row. "gradient": the Fill tool's gradient
// stops, with the same presets, harmony and cosine tabs and stop list as a CPPN layer's palette.
// Both edit live; Cancel and Esc put things back, Use and Enter keep them.
import { useEffect, useRef, useState } from "react";
import { Button, Slider, TextField } from "../components/controls";
import { CloseIcon, HarmonyIcon, RampIcon, WaveIcon } from "../components/icons";
import { helpAttrs } from "../kit/help";
import { useMovable } from "../kit/move";
import type { GradientStop } from "../protocol";
import { useApp } from "../state/store";
import { hexToHsv, hsvToHex, parseHex } from "./colour";
import { CosineTab, HarmonyTab, PaletteBar, PresetsTab, RecentColours, Stops } from "./PaletteWindow";
import { paletteCss, type Palette } from "./palette";

export const MAX_STOPS = 16; // what the engine's fill takes

/** Stops as the engine takes them: at most MAX_STOPS. */
export const limitStops = (stops: GradientStop[]): GradientStop[] => stops.slice(0, MAX_STOPS);

function Shell({ title, name, tabs, onCancel, onUse, children, side }: { title: string; name: string; tabs?: React.ReactNode; onCancel: () => void; onUse: () => void; children: React.ReactNode; side: React.ReactNode }) {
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
      <div className="pw" role="dialog" aria-label={title} aria-modal="true" ref={win.ref} style={win.style}>
        <div className="pw-head" {...win.handle}>
          {title}
          {tabs}
          <button type="button" className="pw-x" aria-label="Close" onClick={onCancel} {...helpAttrs("Close", "Puts things back as they were.", "Esc closes")}>
            <CloseIcon />
          </button>
        </div>
        <div className="pw-body">
          <div className="pw-main">{children}</div>
          <div className="pw-prev">{side}</div>
        </div>
        <div className="pw-foot">
          <span className="pw-keys">
            <b>Esc</b> puts it back · <b>Enter</b> keeps it
          </span>
          <Button onClick={onCancel}>Cancel</Button>
          <Button kind="primary" onClick={onUse}>
            Use
          </Button>
        </div>
      </div>
    </div>
  );
}

/** One of the paint colours: hue, saturation, value and hex, over the Recent row. */
export function ColourWindow({ which, onClose }: { which: "colour" | "background"; onClose: () => void }) {
  const value = useApp((s) => s.brush[which]);
  const setBrush = useApp((s) => s.setBrush);
  const original = useRef(value);
  const [h, s, v] = hexToHsv(value);
  // a grey has no hue of its own: keep the one being dragged
  const hue = useRef(h);
  if (s > 0 && v > 0) hue.current = h;
  const put = (hh: number, ss: number, vv: number) => setBrush({ [which]: hsvToHex(hh, ss, vv) });
  const cancel = () => {
    setBrush({ [which]: original.current });
    onClose();
  };
  return (
    <Shell title={which === "colour" ? "Foreground colour" : "Background colour"} name="paint-colour" onCancel={cancel} onUse={onClose} side={<RecentColours which={which} />}>
      <div className="pw-swatch" style={{ background: value }} />
      <Slider label="Hue" value={hue.current} min={0} max={360} digits={0} suffix="°" onChange={(x) => put(x, s, v)} />
      <Slider label="Saturation" value={s} min={0} max={1} displayScale={100} digits={0} suffix="%" onChange={(x) => put(hue.current, x, v)} />
      <Slider label="Value" value={v} min={0} max={1} displayScale={100} digits={0} suffix="%" onChange={(x) => put(hue.current, s, x)} />
      <TextField label="Hex" value={value} onCommit={(t) => { const hex = parseHex(t); if (hex) setBrush({ [which]: hex }); }} />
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
