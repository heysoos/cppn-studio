// The marquee's and the fill tool's settings, along the top of the canvas while either is the tool.
import { brushTarget } from "../layers/kinds";
import { helpAttrs } from "../kit/help";
import { selectedLayer, useApp } from "../state/store";
import { DEFAULT_FILL, type FillMode } from "../state/selection";
import { canvasRect } from "../render/scheduler";
import { AboveTag, PixelsOrMask } from "./BrushBar";
import { invertSelected, useUi } from "../actions";
import { gradientCss } from "../palette/PaintPalette";
import { Segmented, Slider } from "./controls";

/** In the fill bar: drop the selection, when there is one. */
function Deselect() {
  const selection = useApp((s) => s.selection);
  const setSelection = useApp((s) => s.setSelection);
  if (!selection) return null;
  return (
    <button type="button" className="button" onClick={() => setSelection(null, "Deselect")} {...helpAttrs("Deselect", "Drops the selection: the fill covers all of the layer again.", "`Ctrl+D` · `Esc`")}>
      Deselect
    </button>
  );
}

function SelectionButtons() {
  const selection = useApp((s) => s.selection);
  const setSelection = useApp((s) => s.setSelection);
  const doc = useApp((s) => s.doc);
  const all = () => {
    if (!doc) return;
    const r = canvasRect(doc);
    setSelection({ shape: "rect", box: [r.x0, r.y0, r.x1, r.y1] }, "Select all");
  };
  return (
    <>
      <button type="button" className="button" onClick={all} {...helpAttrs("Select all", "Selects the whole canvas.", "`Ctrl+A`")}>
        All
      </button>
      <button type="button" className="button" disabled={!selection} onClick={invertSelected} {...helpAttrs("Invert", "Selects everything that was not selected, and nothing that was.", "`Ctrl+Shift+I`")}>
        Invert
      </button>
      <button type="button" className="button" disabled={!selection} onClick={() => setSelection(null, "Deselect")} {...helpAttrs("Deselect", "Drops the selection: tools work on all of the layer again.", "`Ctrl+D` · `Esc` · `Ctrl+Shift+D` brings it back")}>
        Deselect
      </button>
    </>
  );
}

export function MarqueeShapes() {
  const shape = useApp((s) => s.marqueeShape);
  const setShape = useApp((s) => s.setMarqueeShape);
  return (
    <Segmented
      value={shape}
      options={[
        { value: "rect", label: "Rectangle" },
        { value: "ellipse", label: "Ellipse" },
      ]}
      onChange={setShape}
      help="The shape a drag selects. The brush, fill and Delete stay inside it."
    />
  );
}

export function MarqueeBar() {
  const tool = useApp((s) => s.tool);
  const quick = useApp((s) => !!s.quick);
  const op = useApp((s) => s.marqueeOp);
  const setOp = useApp((s) => s.setMarqueeOp);
  if (tool !== "marquee" || quick) return null;
  return (
    <div className="brush-bar">
      <MarqueeShapes />
      <Segmented
        value={op}
        options={[
          { value: "new", label: "New", help: "A drag makes a new selection; a drag inside the selection moves it. Arrows nudge it." },
          { value: "add", label: "Add", help: "A drag adds to the selection. Hold `Shift` for one drag." },
          { value: "subtract", label: "Subtract", help: "A drag takes away from the selection. Hold `Alt` for one drag." },
        ]}
        onChange={setOp}
        resetTo="new"
      />
      <SelectionButtons />
    </div>
  );
}

const MODE_HELP: Record<FillMode, string> = {
  colour: "One colour, over all of the layer or the selection.",
  linear: "Drag a line: the colour fades into the second along it.",
  radial: "Drag from a centre: the colour fades into the second around it.",
};

export function FillBar() {
  const tool = useApp((s) => s.tool);
  const brush = useApp((s) => s.brush);
  const setBrush = useApp((s) => s.setBrush);
  const fill = useApp((s) => s.fill);
  const setFill = useApp((s) => s.setFill);
  const layer = useApp(selectedLayer);
  const quick = useApp((s) => !!s.quick);
  if (tool !== "fill" || quick) return null;
  if (!layer) {
    return (
      <div className="brush-bar">
        <span className="brush-what">Select a layer to fill.</span>
      </div>
    );
  }
  const pick = <PixelsOrMask brush={brush} setBrush={setBrush} />;
  const target = brushTarget(layer, brush.on);
  return (
    <div className="brush-bar">
      {pick}
      {target === "locked" && <AboveTag layer={layer} />}
      <Segmented
        value={fill.mode}
        options={[
          { value: "colour", label: "Colour", help: MODE_HELP.colour },
          { value: "linear", label: "Linear", help: MODE_HELP.linear },
          { value: "radial", label: "Radial", help: MODE_HELP.radial },
        ]}
        onChange={(mode) => setFill({ mode })}
      />
      {target === "mask" && (
        <Segmented
          value={brush.erase ? "erase" : "paint"}
          options={[
            { value: "erase", label: "Hide" },
            { value: "paint", label: "Reveal" },
          ]}
          onChange={(mode) => setBrush({ erase: mode === "erase" })}
          help="Hide fills the mask so the layer goes; Reveal brings it back. A gradient fades from one to the other."
        />
      )}
      {target !== "mask" && fill.mode !== "colour" && (
        <button
          type="button"
          className="gradient-strip"
          style={{ background: gradientCss(fill.stops ?? [[0, brush.colour], [1, brush.background]]) }}
          aria-label="Gradient colours"
          onClick={() => useUi.getState().open("paint-gradient")}
          onContextMenu={(e) => {
            e.preventDefault();
            setFill({ stops: null });
          }}
          {...helpAttrs("Gradient colours", "The colours a gradient fades through: foreground to background until you edit them.", "Click opens presets, harmonies and stops · Right-click resets")}
        />
      )}
      <Slider label="Opacity" value={fill.opacity} min={0.01} max={1} displayScale={100} digits={0} suffix="%" resetTo={DEFAULT_FILL.opacity} help="How much the fill covers what is there." onChange={(v) => setFill({ opacity: v })} />
      <Deselect />
    </div>
  );
}
