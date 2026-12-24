// Errors in the page go to the engine, which writes them to logs/errors.log: the native window has
// no console to look in.
import { useUi } from "../actions";
import { selectedLayer, useApp } from "../state/store";
import { trail } from "./trail";

const MOST = 50; // an error in a drawing loop comes every frame

const textOf = (error: unknown) => {
  if (!(error instanceof Error)) return String(error);
  const head = `${error.name}: ${error.message}`;
  return error.stack ? (error.stack.startsWith(head) ? error.stack : `${head}\n${error.stack}`) : head;
};

/** The built file's name holds a hash: which build the places in a stack are of. */
const BUILD = /index-([\w-]+)\.js/.exec(import.meta.url)?.[1] ?? "dev";
const DRAWER = { w: "weights", d: "change", g: "gradients" } as const;

/** What the window shows, in a few words. */
export function openViews(): string {
  const s = useApp.getState();
  const layer = selectedLayer(s);
  const dialog = useUi.getState().dialog;
  return [
    `${layer?.kind === "cppn" || s.panelTab === "effects" ? s.panelTab : "layer"} tab`, // as Properties in App.tsx
    layer && `${layer.kind} layer`,
    `${s.tool} tool`,
    s.weightsOpen && `weights drawer (${DRAWER[s.weightsMode]})`,
    dialog && `${dialog} dialog`,
    s.training?.status === "running" && "training",
  ]
    .filter(Boolean)
    .join(", ");
}

/** Sends each different error once, and only the first of very many. `context`: what goes with it. */
export function errorReporter(send: (message: object) => void, context: () => object = () => ({})) {
  const seen = new Set<string>();
  return (what: string, error: unknown) => {
    const text = textOf(error);
    // the browser says so when a resize is handled a frame later: not a failure
    if (text.includes("ResizeObserver loop") || seen.has(text) || seen.size >= MOST) return;
    seen.add(text);
    send({ type: "ui_error", what, error: text, ...context() });
  };
}

export const reportError = errorReporter((message) => useApp.getState().send(message), () => ({ build: BUILD, view: openViews(), steps: trail.steps() }));

/** Reports what fails outside of drawing the page: event handlers, timers, promises. */
export function reportUncaught(target: Window): void {
  target.addEventListener("error", (e) => reportError("window", e.error ?? e.message));
  target.addEventListener("unhandledrejection", (e) => reportError("promise", e.reason));
}
