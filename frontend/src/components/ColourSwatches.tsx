// The two colours at the foot of the tool bar, as in Photoshop: the front one (brush, fill, a
// gradient's start, new text) over the back one (a gradient's end). Click a swatch to open the colour window,
// the arrow or X swaps them, the small pair or D sets the default colours (white over black). Painting a
// mask they show its greys instead: the front is what a stroke does (white reveals, black hides).
import { useUi } from "../actions";
import { colourOnMask } from "../input/shortcuts";
import { helpAttrs } from "../kit/help";
import { colourKey, DEFAULT_BRUSH, DEFAULT_COLOURS_KEY, SWAP_COLOURS_KEY, swatchColours } from "../state/brush";
import { quickErases, setQuickErase } from "../state/quick";
import { useApp } from "../state/store";

export function ColourSwatches() {
  const brush = useApp((s) => s.brush);
  const setBrush = useApp((s) => s.setBrush);
  const onMask = useApp((s) => colourOnMask(s));
  const quick = useApp((s) => !!s.quick);
  const erases = useApp(quickErases);
  const [front, back] = swatchColours(quick ? { ...brush, erase: erases } : brush, onMask);
  const swap = () => (quick ? setQuickErase(!erases) : setBrush(colourKey(brush, "x", onMask)!));
  const reset = () => (quick ? setQuickErase(false) : setBrush(colourKey(brush, "d", onMask)!));
  const swatch = (which: "colour" | "background", value: string, name: string, help: string) =>
    onMask ? (
      <button type="button" className={`colour-swatch tool-${which}`} style={{ background: value }} aria-label={name} onClick={swap} {...(quick ? helpAttrs(name, "In Quick mask white adds to the selection and black subtracts.", "Click swaps · `X` swaps · `D` adds") : helpAttrs(name, "On a mask the colours are Reveal (white) and Hide (black).", "Click swaps · `X` swaps · `D` reveals"))} />
    ) : (
      <button
        type="button"
        className={`colour-swatch tool-${which}`}
        style={{ background: value }}
        aria-label={name}
        onClick={() => useUi.getState().open(which === "colour" ? "paint-fg" : "paint-bg")}
        {...helpAttrs(name, help, `Click opens the colour window · Right-click resets · ${SWAP_COLOURS_KEY} · ${DEFAULT_COLOURS_KEY}`)}
        onContextMenu={(e) => {
          e.preventDefault();
          setBrush({ [which]: DEFAULT_BRUSH[which] });
        }}
      />
    );
  return (
    <div className="tool-colours">
      {swatch("background", back, "Background colour", "The second colour: where a gradient ends, and what `X` swaps in.")}
      {swatch("colour", front, "Foreground colour", "The colour the brush, fill, gradient start and new text use.")}
      <button type="button" className="tool-swap" aria-label="Swap colours" onClick={swap} {...helpAttrs("Swap colours", "Swaps the two colours.", "`X`")}>
        ⇄
      </button>
      <button type="button" className="tool-reset" aria-label="Default colours" onClick={reset} {...helpAttrs("Default colours", "White over black; on a mask, Reveal.", "`D`")}>
        <i />
        <i />
      </button>
    </div>
  );
}
