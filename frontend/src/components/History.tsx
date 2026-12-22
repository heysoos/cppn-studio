// The history of edits: the last one's name beside undo and redo, the last ten in a list under it,
// and every step with its picture in a window (All…). See history/steps.ts.
import { memo, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { useUi } from "../actions";
import { Icon } from "../effects/icons";
import { goToStep } from "../history/go";
import { kindOf, place, shortLabel, shortList, useHistory, type StepKind } from "../history/steps";
import { helpAttrs } from "../kit/help";
import { useMovable } from "../kit/move";
import type { Step } from "../protocol";
import { useApp } from "../state/store";
import { commitText } from "../text/session";
import { BrushIcon, BucketIcon, ChevronIcon, CloseIcon, EraserIcon, LayerIcon, MarqueeIcon, MaskIcon, NetworkIcon, OpenIcon, TypeIcon } from "./icons";

const ICONS: Record<StepKind, ReactNode> = {
  brush: <BrushIcon />,
  eraser: <EraserIcon />,
  fill: <BucketIcon />,
  marquee: <MarqueeIcon />,
  mask: <MaskIcon />,
  fx: <Icon name="fx" size={16} />,
  net: <NetworkIcon />,
  train: <Icon name="train" size={16} />,
  text: <TypeIcon />,
  open: <OpenIcon />,
  layer: <LayerIcon />,
};

type When = "undone" | "now" | "done";
const when = (index: number, cur: number): When => (index > cur ? "undone" : index === cur ? "now" : "done");

function rowAttrs(step: Step, at: When) {
  const help =
    at === "undone" ? "An undone step. Goes forward to it."
    : at === "now" ? "Where the picture is now."
    : step.op === "open" ? "Goes back to the project as it was opened."
    : step.op === "new" ? "Goes back to the new project."
    : "Goes back to just after this step; the later ones stay until the next edit."; // prettier-ignore
  return { "aria-current": at === "now" ? ("step" as const) : undefined, "data-undone": at === "undone" ? "" : undefined, ...helpAttrs(step.label, help, at === "now" ? undefined : "Click goes there") };
}

/** The last edit's name; a click opens the ones around it. It keeps a fixed place: a longer name moves nothing. */
export function HistoryMenu() {
  const steps = useHistory((s) => s.steps);
  const at = useHistory((s) => s.at);
  const [open, setOpen] = useState(false);
  const [key, setKey] = useState(-1); // the row the arrow keys are on; -1 until they are used
  const root = useRef<HTMLDivElement>(null);
  const cur = place(steps, at);
  const rows = shortList(steps, cur);

  const close = () => {
    setOpen(false);
    setKey(-1);
  };
  const go = (step: Step) => {
    if (useApp.getState().transforming) close(); // the question comes over the list
    goToStep(step.id);
    setKey(-1);
  };

  const onKey = useRef<(e: KeyboardEvent) => void>(() => {});
  onKey.current = (e) => {
    const ui = useUi.getState();
    if (e.ctrlKey || e.metaKey || e.altKey || ui.confirm || ui.dialog) return;
    const now = rows.findIndex((r) => r.index === cur);
    if (e.key === "Escape") close();
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") setKey(Math.max(0, Math.min(rows.length - 1, (key < 0 ? now : key) + (e.key === "ArrowDown" ? 1 : -1))));
    else if (e.key === "Enter" && rows[key]) go(rows[key].step);
    else return;
    // the list has these keys while it is open: they must not move the layer or drop the selection
    e.preventDefault();
    e.stopImmediatePropagation();
  };
  useEffect(() => {
    if (!open) return;
    const down = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) close();
    };
    const keys = (e: KeyboardEvent) => onKey.current(e);
    window.addEventListener("pointerdown", down, true);
    window.addEventListener("keydown", keys, true);
    return () => {
      window.removeEventListener("pointerdown", down, true);
      window.removeEventListener("keydown", keys, true);
    };
  }, [open]);

  if (!steps.length) return <div className="menu hist-menu" />;
  return (
    <div className="menu hist-menu" ref={root}>
      <button
        type="button"
        className="menu-button hist-label"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => {
          if (open) return close();
          commitText(); // the list has the keys now, and what was typed is a step in it
          setOpen(true);
        }}
        {...helpAttrs("History", "The last edit. Opens the ones before it, to go back to any of them.", "Click opens · `Ctrl+Z` undoes · `Ctrl+Y` redoes · `Esc` closes")}
      >
        <span className="hist-name">{shortLabel(steps[cur])}</span>
        <ChevronIcon />
      </button>
      {open && (
        <div className="menu-list hist-pop" role="menu" aria-label="History" data-keys={key >= 0 ? "" : undefined}>
          {rows.map(({ step, index, count }, n) => (
            <button key={step.id} type="button" role="menuitem" className="hist-row" data-at={n === key ? "" : undefined} onClick={() => go(step)} {...rowAttrs(step, when(index, cur))}>
              {ICONS[kindOf(step)]}
              <span className="hist-what">
                {step.label}
                {count > 1 && <span className="n"> ×{count}</span>}
              </span>
              {step.layer && <span className="of">{step.layer}</span>}
            </button>
          ))}
          <div className="hist-foot">
            <button
              type="button"
              role="menuitem"
              onClick={() => {
                close();
                useHistory.setState({ open: true });
              }}
              {...helpAttrs("All", "Every step, with a picture each.", "Click opens")}
            >
              <span>All…</span>
              <span>{steps.length === 2 ? "1 step" : `${steps.length - 1} steps`}</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

/** A step in the window. On its own, so that a picture coming in, or a new step, draws only its own row again. */
const WindowRow = memo(function WindowRow({ step, at }: { step: Step; at: When }) {
  const picture = useHistory((s) => s.pictures[step.id]);
  return (
    <button type="button" className="hist-row pic" onClick={() => goToStep(step.id)} {...rowAttrs(step, at)}>
      <span className="hist-pic">{picture && <img src={picture} alt="" draggable={false} />}</span>
      <span className="two">
        <span>{step.label}</span>
        <small>{step.layer ?? (step.op === "open" || step.op === "new" ? "" : "Canvas")}</small>
      </span>
      <span className="of">{ICONS[kindOf(step)]}</span>
    </button>
  );
});

let leftSize: { width: string; height: string } | null = null; // as it was last left, while the app runs

function HistoryPalette() {
  const steps = useHistory((s) => s.steps);
  const at = useHistory((s) => s.at);
  const connected = useApp((s) => s.connected);
  const win = useMovable("history");
  const box = useRef<HTMLElement | null>(null);
  const list = useRef<HTMLDivElement>(null);
  const cur = place(steps, at);

  // the engine draws the pictures only while this window is open
  useEffect(() => {
    if (!connected) return;
    useApp.getState().send({ type: "step_pictures", on: true });
    return () => useApp.getState().send({ type: "step_pictures", on: false });
  }, [connected]);
  useLayoutEffect(() => {
    const el = box.current!;
    if (leftSize) Object.assign(el.style, leftSize);
    return () => {
      leftSize = { width: el.style.width, height: el.style.height };
    };
  }, []);
  // where the picture is stays in sight, as steps are made and undone
  useLayoutEffect(() => {
    list.current?.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest" });
  }, [at]);

  return (
    <section
      className="hist-win"
      aria-label="History"
      ref={(el) => {
        box.current = el;
        win.ref(el);
      }}
      style={win.style}
    >
      <header {...win.handle} {...helpAttrs("History", "Every step since the project was opened, newest first; the last 200 are kept.", "Drag moves the window · `Ctrl+Z` undoes · `Ctrl+Y` redoes")}>
        <b>History</b>
        <span>
          {cur} of {steps.length - 1}
        </span>
        <button type="button" className="icon-button" aria-label="Close" onClick={() => useHistory.setState({ open: false })} {...helpAttrs("Close", "Closes the window.")}>
          <CloseIcon />
        </button>
      </header>
      <div className="hist-list" ref={list}>
        {steps.map((step, index) => <WindowRow key={step.id} step={step} at={when(index, cur)} />).reverse()}
      </div>
    </section>
  );
}

export function HistoryWindow() {
  return useHistory((s) => s.open) ? <HistoryPalette /> : null;
}
