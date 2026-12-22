// The palette windows for painting. ColourWindow: one of the two paint colours, in the colour picker.
// GradientWindow: the Fill tool's gradient stops, with the same presets, harmony and cosine tabs and stop
// list as a CPPN layer's palette. Both edit live; Apply or Enter applies, Cancel or Esc restores what was there.
import { useRef, useState } from "react";
import { Button } from "../components/controls";
import { HarmonyIcon, RampIcon, WaveIcon } from "../components/icons";
import type { GradientStop } from "../protocol";
import { useApp } from "../state/store";
import { ColourPicker, Shell } from "./ColourPicker";
import { CosineTab, HarmonyTab, PaintRecent, PaletteBar, PresetsTab, Stops } from "./PaletteWindow";
import { paletteCss, type Palette } from "./palette";

export const MAX_STOPS = 16; // what the engine's fill takes

/** Stops as the engine takes them: at most MAX_STOPS. */
export const limitStops = (stops: GradientStop[]): GradientStop[] => stops.slice(0, MAX_STOPS);

/** One of the paint colours in the colour picker: the front one or the one behind it. */
export function ColourWindow({ which, onClose }: { which: "colour" | "background"; onClose: () => void }) {
  const value = useApp((s) => s.brush[which]);
  const setBrush = useApp((s) => s.setBrush);
  return <ColourPicker title={which === "colour" ? "Foreground colour" : "Background colour"} value={value} onChange={(hex) => setBrush({ [which]: hex })} onClose={onClose} live />;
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
  // no stops of its own: the gradient follows the two paint colours
  const hold = () => {
    const { stops: before } = useApp.getState().fill;
    return () => setFill({ stops: before });
  };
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
          <Stops stops={stops} onChange={(gradient) => change({ gradient })} hold={hold} />
          <Button onClick={() => setFill({ stops: null })} help="Back to the foreground colour fading into the background.">
            Foreground → background
          </Button>
          <PaintRecent />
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
