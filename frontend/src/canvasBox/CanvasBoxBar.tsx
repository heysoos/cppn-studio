// The canvas box's settings, along the top of the canvas while it is open.
import { Segmented } from "../components/controls";
import { helpAttrs } from "../kit/help";
import { useApp } from "../state/store";
import { nameOf, ratioOf, type Unit } from "./sizes";
import { applyBox, boxOpen, cancelBox, gridMode, perUnit, setGrid, setUnit, useCanvasBox, type GridMode } from "./state";

export const GRID_CHOICES: { value: GridMode; label: string }[] = [
  { value: "near", label: "Highlight" },
  { value: "all", label: "On" },
  { value: "off", label: "Off" },
];

/** A box's size in words: the size itself, its name if it has one, its proportions and its pixels. */
export function sizeWords(w: number, h: number, unit: Unit, per: number): { size: string; name?: string; ratio?: string; pixels?: string } {
  const say = (v: number) => (unit === "in" ? String(Number((v / per).toFixed(2))) : String(v));
  const size = `${say(w)} × ${say(h)}`;
  const name = nameOf(w / per, h / per, unit, per);
  const ratio = ratioOf(w, h);
  return { size: `${size} ${unit}`, name: name === size ? undefined : name, ratio: ratio && ratio.join(":"), pixels: unit === "in" ? `${w} × ${h} px` : undefined };
}

export function CanvasBoxBar() {
  const { rect, snap, held, unit } = useCanvasBox();
  const open = useCanvasBox(boxOpen);
  const mode = useCanvasBox(gridMode);
  const doc = useApp((s) => s.doc);
  if (!open || !rect || !doc) return null;
  const { size, name, ratio } = sizeWords(rect.w, rect.h, unit, perUnit(doc, unit));
  return (
    <div className="brush-bar canvas-box-bar">
      <button type="button" className="button" aria-pressed={snap || held} onClick={() => useCanvasBox.setState({ snap: !snap })} {...helpAttrs("Snap", "Lands on good sizes, common proportions and the grid.", "Hold `Ctrl` to snap for one drag")}>
        Snap
      </button>
      <span className="brush-what">Grid</span>
      <Segmented value={mode} options={GRID_CHOICES.map((g) => ({ ...g, ...helpFor(g.value) }))} onChange={setGrid} resetTo="near" />
      <Segmented
        value={unit}
        options={[
          { value: "in", label: "in", help: "Counts in inches, with print sizes to snap to." },
          { value: "px", label: "px", help: "Counts in pixels, with screen sizes to snap to." },
        ]}
        onChange={setUnit}
      />
      <span className="brush-what canvas-box-size">{[size, name ?? ratio].filter(Boolean).join(" · ")}</span>
      <button type="button" className="button button-primary" onClick={applyBox} {...helpAttrs("Apply", "Makes the canvas this size. The art stays where it is.", "`Enter`")}>
        Apply
      </button>
      <button type="button" className="button" onClick={cancelBox} {...helpAttrs("Cancel", "Leaves the canvas as it was.", "`Esc`")}>
        Cancel
      </button>
    </div>
  );
}

const helpFor = (mode: GridMode) => ({ help: mode === "near" ? "Shows the grid round the pointer and along the canvas's edge." : mode === "all" ? "Shows all of the grid." : "Shows no grid. Snapping works as before.", keys: "`Shift+G`" });
