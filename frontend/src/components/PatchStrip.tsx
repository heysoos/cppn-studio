// The patches a layer's training looks at, drawn under the Sampling picture: the target in each
// patch and, while the layer trains, what it makes there. They change as the steps do.
import { useEffect, useState } from "react";
import { helpAttrs } from "../kit";
import { cellsAcross, patchCaption, spriteAt, type Patches } from "../patches";
import { useWidth } from "../kit/useWidth";
import { PlusIcon } from "./icons";

const EVERY_MS = 500; // how often the patches are asked for while the layer trains

/** The patches of `layerId`, asked of the engine again whenever `key` changes and, while `live`,
 * twice a second. Null while there is nothing to show. */
export function usePatches(layerId: string, key: string, wanted: boolean, live: boolean): Patches | null {
  const [patches, setPatches] = useState<Patches | null>(null);
  useEffect(() => {
    if (!wanted) {
      setPatches(null);
      return;
    }
    let on = true;
    let busy = false;
    const ask = () => {
      if (busy) return; // the engine is still answering the last one
      busy = true;
      fetch(`/api/layers/${layerId}/patches`)
        .then((r) => (r.ok ? r.json() : null))
        .then((got) => on && setPatches(got))
        .catch(() => on && setPatches(null))
        .finally(() => (busy = false));
    };
    const first = setTimeout(ask, live ? 0 : 200);
    const again = live ? setInterval(ask, EVERY_MS) : 0;
    return () => {
      on = false;
      clearTimeout(first);
      if (again) clearInterval(again);
    };
  }, [layerId, key, wanted, live]);
  return wanted ? patches : null;
}

type Drawing = {
  /** Whether the picture above is waiting for a patch to be drawn. */
  drawing: boolean;
  onDraw: (on: boolean) => void;
  /** Remove drawn patch `i`, or all of them. */
  onRemove: (i: number) => void;
  onClear: () => void;
};

export function PatchStrip({ patches, hot, onHot, drawing, onDraw, onRemove, onClear }: { patches: Patches | null; hot: number | null; onHot: (i: number | null) => void } & Drawing) {
  const [ref, width] = useWidth<HTMLDivElement>(300);
  if (!patches) return <div ref={ref} className="patch-strip" />;
  const sheet = patches.sheet;
  const drawn = patches.drawn ?? 0;
  const across = cellsAcross(patches.count + 1, width);
  return (
    <div ref={ref} className="patch-strip" {...helpAttrs("Patches", "The close-up squares the last step compared with the target. Point at one to find it on the picture above.")}>
      {sheet && (
        <div className="patch-cells" style={{ gridTemplateColumns: `repeat(${across}, 1fr)` }}>
          {Array.from({ length: patches.count }, (_, i) => (
            <div key={i} className="patch-cell" data-hot={hot === i || undefined} data-drawn={i < drawn || undefined} onPointerEnter={() => onHot(i)} onPointerLeave={() => onHot(null)}>
              {Array.from({ length: patches.rows }, (_, row) => (
                <div key={row} className="patch-picture" style={{ backgroundImage: `url(${sheet})`, ...spriteAt(i, row, patches.count, patches.rows) }} />
              ))}
              {i < drawn && (
                <button type="button" className="patch-remove" aria-label="Remove this patch" onClick={() => onRemove(i)} {...helpAttrs("Remove patch", "Takes this drawn patch out of training.")}>
                  ×
                </button>
              )}
            </div>
          ))}
          <button
            type="button"
            className="patch-add"
            aria-label="Draw a patch"
            aria-pressed={drawing}
            onClick={() => onDraw(!drawing)}
            {...helpAttrs("Draw a patch", "Outline any shape on the picture above: every step looks at it, and only inside it.", "Click, then drag on the picture · `Esc` cancels")}
          >
            <PlusIcon />
          </button>
        </div>
      )}
      <div className="row patch-foot">
        <p className="caption">{patchCaption(patches)}</p>
        {drawn > 0 && (
          <button type="button" className="patch-clear" onClick={onClear} {...helpAttrs("Clear", "Removes every drawn patch.")}>
            Clear
          </button>
        )}
      </div>
    </div>
  );
}
