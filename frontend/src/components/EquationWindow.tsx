// The inputs in a bigger window: the formulas with wide fields, the functions to insert, what
// Randomise picks from, then the Fourier features and the latent. Opened by Editor in Inputs.
// It edits whichever CPPN layer is selected; with none it closes.
import { useEffect, type ReactNode, type PointerEvent as ReactPointerEvent } from "react";
import { useUi } from "../actions";
import { helpAttrs } from "../kit/help";
import { useMovable } from "../kit/move";

let mounted = 0;

type Focused = { matches?: (selector: string) => boolean } | null;

/** Whether Esc closes the window: not while a confirm is asked over it, nor from a field that
 * Esc cancels (a number being typed); a formula field gives it up. */
export function escClosesEditor(target: Focused, confirmOpen: boolean): boolean {
  if (confirmOpen) return false;
  return !(target?.matches?.("input, textarea, select") && !target.matches("input.input-text"));
}

export function EquationWindow({ inputs, side, onClose }: { inputs: ReactNode; side: ReactNode; onClose: () => void }) {
  const win = useMovable("equations");
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && escClosesEditor(e.target as Element | null, !!useUi.getState().confirm)) onClose();
    };
    // caught before the formula fields, which keep their keys to themselves
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onClose]);
  // Another CPPN layer mounts a new window at once; a pixel layer or another tab leaves none: close then.
  useEffect(() => {
    mounted++;
    return () => {
      mounted--;
      requestAnimationFrame(() => {
        if (mounted === 0 && useUi.getState().dialog === "equations") useUi.getState().open(null);
      });
    };
  }, []);
  // A press on the dim background closes it, and its click is swallowed.
  const onScrimDown = (e: ReactPointerEvent) => {
    if (e.target !== e.currentTarget) return;
    e.preventDefault();
    const swallow = (c: MouseEvent) => {
      c.stopPropagation();
      c.preventDefault();
    };
    window.addEventListener("click", swallow, { capture: true, once: true });
    window.setTimeout(() => window.removeEventListener("click", swallow, true), 400);
    onClose();
  };
  return (
    <div className="scrim scrim-faint eqw-scrim" onPointerDown={onScrimDown}>
      <div className="eqw" role="dialog" aria-label="Inputs" ref={win.ref} style={win.style}>
        <div className="pw-head eqw-head" {...win.handle}>
          Inputs
          <span className="eqw-what">equations · functions · Fourier · latent</span>
          <button type="button" className="pw-x" aria-label="Close" onClick={onClose} {...helpAttrs("Close", "Closes the editor. Edits stay.", "`Esc` closes")}>
            ×
          </button>
        </div>
        <div className="eqw-body">
          <div className="eqw-col">{inputs}</div>
          <div className="eqw-col">{side}</div>
        </div>
      </div>
    </div>
  );
}
