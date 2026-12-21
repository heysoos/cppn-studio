// All effects: every effect in a window over the middle of the screen, like TouchDesigner's operator
// list. Type to search, arrows move, Enter or a click adds to the selected layer. The pin on a row
// puts it in + Effect.
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useUi } from "../actions";
import { describe } from "../input/keys";
import { helpAttrs } from "../kit";
import { useMovable } from "../kit/move";
import type { EffectSpec } from "../protocol";
import { selectedLayer, useApp } from "../state/store";
import { filterEffects, hitRange, moveCurrent, opensAllEffects, pins, sideways, usePins, whereLabel } from "./effectList";
import { Pic, pickerLook, pickerPicture, useLayerPicture } from "./EffectsTab";
import { EffectIcon, Icon } from "./icons";

const MARK: Record<EffectSpec["training"], string> = { exact: "", soft: "≈", skip: "∅" };
const MARK_TEXT: Record<EffectSpec["training"], string> = {
  exact: "Trains exactly.",
  soft: "≈ Trains through a smooth stand-in.",
  skip: "∅ Not trained: training sees the picture before it.",
};


/** Tab over the canvas or the Effects tab opens the window; the window itself while it is open. */
export function AllEffectsHost() {
  const open = useUi((s) => s.dialog === "effects");
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const ui = useUi.getState();
      const app = useApp.getState();
      const active = document.activeElement;
      const where = {
        focused: describe(active),
        inDialog: !!active?.closest('[role="dialog"], .dialog'),
        dialogOpen: !!ui.dialog || !!ui.confirm || !!app.recovery || !app.doc,
        over: app.panelTab === "effects" || !!document.querySelector(".stage:hover"),
      };
      if (!opensAllEffects(e, where)) return;
      e.preventDefault();
      ui.open("effects");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return open ? <AllEffects onClose={() => useUi.getState().open(null)} /> : null;
}

function AllEffects({ onClose }: { onClose: () => void }) {
  const win = useMovable("effects");
  const catalogue = useApp((s) => s.effectCatalogue);
  const layer = useApp(selectedLayer);
  const sendCmd = useApp((s) => s.sendCmd);
  const setPanelTab = useApp((s) => s.setPanelTab);
  const pinned = usePins(catalogue);
  const raw = useLayerPicture(layer, "all-effects");
  const [query, setQuery] = useState("");
  const [cur, setCur] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const specs = Object.values(catalogue);
  const groups = useMemo(() => filterEffects(Object.values(catalogue), query), [catalogue, query]);
  const order = groups.flatMap(([, s]) => s.map((x) => x.kind));
  const current = cur && order.includes(cur) ? cur : (order[0] ?? null);
  const spec = current ? catalogue[current] : undefined;

  useEffect(() => input.current?.focus(), []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose(); // also when focus has left the search
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  useEffect(() => {
    if (current) list.current?.querySelector(`[data-kind="${CSS.escape(current)}"]`)?.scrollIntoView({ block: "nearest" });
  }, [current]);

  const add = (kind: string, keepOpen = false) => {
    if (!layer) return;
    sendCmd({ op: "add_effect", id: layer.id, kind });
    setPanelTab("effects");
    if (!keepOpen) onClose();
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      setCur(moveCurrent(order, current, e.key === "ArrowDown" ? 1 : -1));
    } else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && !query && current && list.current) {
      // left and right move the caret while there is text to move it through
      e.preventDefault();
      const rects: Record<string, { x: number; y: number }> = {};
      for (const el of list.current.querySelectorAll<HTMLElement>("[data-kind]")) {
        const r = el.getBoundingClientRect();
        rects[el.dataset.kind!] = { x: Math.round(r.left), y: r.top };
      }
      setCur(sideways(rects, current, e.key === "ArrowRight" ? 1 : -1));
    } else if (e.key === "Enter" && current) {
      e.preventDefault();
      add(current, e.shiftKey);
    }
  };

  // A press on the scrim closes the window and nothing else: the click that follows is swallowed.
  const onScrimDown = (e: React.PointerEvent) => {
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

  const name = (label: string): ReactNode => {
    const hit = hitRange(label, query);
    if (!hit) return label;
    return (
      <>
        {label.slice(0, hit[0])}
        <mark className="allfx-hit">{label.slice(hit[0], hit[1])}</mark>
        {label.slice(hit[1])}
      </>
    );
  };

  return (
    <div className="scrim" onPointerDown={onScrimDown}>
      <div className="allfx" role="dialog" aria-label="All effects" aria-modal="true" ref={win.ref} style={win.style}>
        <div className="allfx-head" {...win.handle}>
          <label className="allfx-search">
            <Icon name="search" />
            <input
              ref={input}
              value={query}
              placeholder={`Search ${specs.length} effects`}
              aria-label="Search effects"
              aria-controls="allfx-list"
              aria-activedescendant={current ? `allfx-${current}` : undefined}
              autoComplete="off"
              spellCheck={false}
              onChange={(e) => {
                setQuery(e.target.value);
                setCur(null); // the first match
              }}
              onKeyDown={onKeyDown}
            />
          </label>
          <span className="allfx-where" data-none={!layer || undefined}>
            {whereLabel(layer)}
          </span>
          <button type="button" className="allfx-x" aria-label="Close" onClick={onClose} {...helpAttrs("Close", "Closes the list without adding anything.", "Esc closes")}>
            ×
          </button>
        </div>
        <div className="allfx-body">
          <div className="allfx-list" id="allfx-list" role="listbox" aria-label="Effects" ref={list}>
            {groups.map(([group, members]) => (
              <div key={group} className="allfx-fam" role="group" aria-label={group}>
                <div className="kit-label">{group}</div>
                {members.map((s) => (
                  <div
                    key={s.kind}
                    id={`allfx-${s.kind}`}
                    role="option"
                    aria-selected={s.kind === current}
                    aria-disabled={!layer || undefined}
                    className="allfx-item"
                    data-kind={s.kind}
                    data-cur={s.kind === current || undefined}
                    data-pinned={pinned.has(s.kind) || undefined}
                    onMouseEnter={() => setCur(s.kind)}
                    onMouseDown={(e) => e.preventDefault()} // the search keeps the focus
                    onClick={(e) => add(s.kind, e.shiftKey)}
                  >
                    <EffectIcon svg={s.icon} />
                    <span className="allfx-name">{name(s.label)}</span>
                    <span className="allfx-mark">{MARK[s.training]}</span>
                    <button
                      type="button"
                      tabIndex={-1}
                      className="allfx-pin"
                      aria-pressed={pinned.has(s.kind)}
                      aria-label={pinned.has(s.kind) ? `Unpin ${s.label}` : `Pin ${s.label}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        pins.toggle(s.kind);
                      }}
                      onContextMenu={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        pins.reset();
                      }}
                      {...helpAttrs(pinned.has(s.kind) ? "Pinned" : "Pin", "Pinned effects are the ones + Effect shows.", "Click pins or unpins · right-click resets the pins")}
                    >
                      <Icon name="pin" size={12} />
                    </button>
                  </div>
                ))}
              </div>
            ))}
            {!groups.length && <p className="caption">{specs.length ? `No effect matches “${query.trim()}”.` : "The engine has not sent its effects yet."}</p>}
          </div>
          <div className="allfx-prev">
            {layer && spec ? <Pic raw={pickerPicture(raw, spec)} look={pickerLook(layer, spec)} /> : <span className="fx-pic" />}
            {spec && (
              <>
                <div className="allfx-prev-title">
                  <EffectIcon svg={spec.icon} />
                  {spec.label}
                </div>
                <p className="allfx-prev-help">{spec.help}</p>
                <p className="allfx-prev-train">{spec.training_note && spec.training !== "exact" ? `${MARK[spec.training]} ${spec.training_note}` : MARK_TEXT[spec.training]}</p>
              </>
            )}
            {!layer && <p className="caption allfx-note">Select a layer to add effects; you can still look through them here.</p>}
          </div>
        </div>
        <div className="allfx-foot">
          <span>
            <b>Click</b> or <b>Enter</b> adds
          </span>
          <span>
            <b>Shift</b>-click adds and keeps this open
          </span>
          <span>
            <b>↑ ↓ ← →</b> move
          </span>
          <span>
            <b>Esc</b> closes
          </span>
        </div>
      </div>
    </div>
  );
}
