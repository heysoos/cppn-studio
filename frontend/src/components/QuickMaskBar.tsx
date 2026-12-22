// Quick mask's button at the foot of the tool bar, and its bar along the top of the canvas.
import { invertSelected, toggleQuick } from "../actions";
import { Icon } from "../effects/icons";
import { helpAttrs } from "../kit/help";
import { MASK_TIPS } from "../state/brush";
import { leaveQuick, quickErases, setQuickErase } from "../state/quick";
import { paints, useApp } from "../state/store";
import { brushMeters, TipTiles } from "./BrushBar";
import { IconButton, Segmented } from "./controls";
import { CheckIcon, PlusIcon, MinusIcon, QuickMaskIcon } from "./icons";
import { MarqueeShapes } from "./SelectBars";

export function QuickMaskButton() {
  const on = useApp((s) => !!s.quick);
  return (
    <IconButton title="Quick mask" help="Turns the selection into a mask to paint, and back." keys="`Q` · `Enter`: done · `Esc`: cancel" active={on} onClick={toggleQuick}>
      <QuickMaskIcon />
    </IconButton>
  );
}

export function QuickMaskBar() {
  const quick = useApp((s) => s.quick);
  const tool = useApp((s) => s.tool);
  const brush = useApp((s) => s.brush);
  const setBrush = useApp((s) => s.setBrush);
  const erases = useApp(quickErases);
  const heightPx = useApp((s) => s.doc?.canvas.height_px ?? 1000);
  if (!quick) return null;
  const { size, hardness, opacity } = brushMeters(brush, setBrush, heightPx, "How strongly a stroke selects.");
  return (
    <div className="brush-bar quick-bar">
      <span className="quick-tag" {...helpAttrs("Quick mask", "The selection as a mask to paint: red is not selected. Brush, Eraser and Fill change it.", "`Q` or `Enter`: done · `Esc`: cancel")}>
        <QuickMaskIcon />
        Quick mask
      </span>
      <Segmented
        value={erases ? "subtract" : "add"}
        options={[
          { value: "add", label: "Add", icon: <PlusIcon />, help: "Paints more of the picture into the selection.", keys: "`X` switches" },
          { value: "subtract", label: "Subtract", icon: <MinusIcon />, help: "Paints it out of the selection.", keys: "`X` switches · `E` does the same" },
        ]}
        onChange={(mode) => setQuickErase(mode === "subtract")}
      />
      {tool === "marquee" && <MarqueeShapes />}
      {paints(tool) && (
        <>
          <TipTiles names={MASK_TIPS} brush={brush} setBrush={setBrush} />
          {size}
          {hardness}
          {opacity}
        </>
      )}
      <span>
        <Segmented
          value={quick.view}
          options={[
            { value: "overlay", label: "Overlay", icon: <Icon name="viewoverlay" size={13} />, help: "Washes what is not selected in red." },
            { value: "mask", label: "Mask only", icon: <Icon name="viewmask" size={13} />, help: "The selection alone: white is selected, grey partly." },
          ]}
          onChange={(view) => useApp.setState({ quick: { ...quick, view } })}
        />
      </span>
      <button type="button" className="button" onClick={invertSelected} {...helpAttrs("Invert", "Selects everything that was not selected, and nothing that was.", "`Ctrl+Shift+I`")}>
        Invert
      </button>
      <button type="button" className="button" onClick={() => leaveQuick()} {...helpAttrs("Done", "Turns the mask back into a selection.", "`Q` or `Enter` · `Esc` cancels")}>
        <CheckIcon />
        Done
      </button>
    </div>
  );
}
