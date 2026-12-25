// A click never leaves focus behind on a button: a key pressed afterwards (Enter, D, A...) must not
// click it again or draw a focus ring. Tab still focuses, and shows the ring.
import { describe, expect, it } from "vitest";
import { dropPointerFocus, keepsPointerFocus } from "./focus";
import type { Focused } from "./keys";

type Fake = { tag: string; type?: string; role?: string; keeps?: boolean; canvas?: boolean; quiet?: boolean; blurred: number; blur(): void; contains(other: unknown): boolean };
const el = (tag: string, more: Partial<Fake> = {}): Fake => {
  const made: Fake = { tag, blurred: 0, ...more, blur: () => {}, contains: (other) => other === made };
  made.blur = () => {
    made.blurred += 1;
    if (doc.activeElement === made) doc.activeElement = null;
  };
  return made;
};
const doc: { activeElement: Fake | null } = { activeElement: null };
const read = (e: unknown): (Focused & { keeps?: boolean; canvas?: boolean }) | null => {
  const f = e as Fake;
  return { tag: f.tag, type: f.type, role: f.role, keeps: f.keeps, canvas: f.canvas };
};
const quiet = (e: unknown) => {
  (e as Fake).quiet = true;
};

function setup() {
  const win = new EventTarget();
  doc.activeElement = null;
  dropPointerFocus(win, doc, read, quiet);
  /** A click: pointerdown on `target`, which takes focus, then pointerup. */
  const click = (target: Fake, takesFocus = true) => {
    const down = new Event("pointerdown");
    Object.defineProperty(down, "target", { value: target });
    win.dispatchEvent(down);
    if (takesFocus) {
      doc.activeElement = target;
      const focus = new Event("focusin");
      Object.defineProperty(focus, "target", { value: target });
      win.dispatchEvent(focus);
    }
    win.dispatchEvent(new Event("pointerup"));
  };
  return { win, click };
}

describe("focus after a click", () => {
  it("leaves a clicked button (tool bar, brush bar, any button)", () => {
    const { click } = setup();
    const button = el("BUTTON");
    click(button);
    expect(button.blurred).toBe(1);
    expect(doc.activeElement).toBeNull();
  });

  it("leaves a clicked tab or role=button", () => {
    const { click } = setup();
    for (const role of ["tab", "button"]) {
      const it = el("DIV", { role });
      click(it);
      expect(it.blurred).toBe(1);
    }
  });

  it("leaves a text field when the canvas is pressed, which takes no focus itself", () => {
    const { click } = setup();
    const field = el("INPUT", { type: "text" });
    click(field);
    click(el("CANVAS", { canvas: true }), false);
    expect(field.blurred).toBe(1);
    expect(doc.activeElement).toBeNull();
  });

  it("leaves the text being typed on the canvas alone, and a field when a panel is pressed", () => {
    const { click } = setup();
    for (const [field, pressed] of [[el("TEXTAREA", { canvas: true }), el("CANVAS", { canvas: true })], [el("INPUT", { type: "text" }), el("DIV")]]) {
      click(field);
      click(pressed, false);
      expect(field.blurred).toBe(0);
    }
  });

  it("stays in text fields, selects and anything marked to keep it", () => {
    const { click } = setup();
    for (const keep of [el("INPUT", { type: "text" }), el("TEXTAREA"), el("SELECT"), el("BUTTON", { keeps: true })]) {
      click(keep);
      expect(keep.blurred).toBe(0);
      expect(doc.activeElement).toBe(keep);
    }
  });

  it("keeps a clicked slider, range or radio, whose arrow keys step it (they would nudge the layer otherwise), with no ring", () => {
    const { click } = setup();
    for (const keep of [el("DIV", { role: "slider" }), el("INPUT", { type: "range" }), el("INPUT", { type: "radio" })]) {
      click(keep);
      expect(keep.blurred).toBe(0);
      expect(doc.activeElement).toBe(keep);
      expect(keep.quiet).toBe(true);
    }
  });

  it("leaves alone focus that a press handler moved somewhere else (the canvas to its text field)", () => {
    const { win } = setup();
    const canvas = el("DIV");
    const field = el("TEXTAREA");
    const down = new Event("pointerdown");
    Object.defineProperty(down, "target", { value: canvas });
    win.dispatchEvent(down);
    doc.activeElement = field;
    const focus = new Event("focusin");
    Object.defineProperty(focus, "target", { value: field });
    win.dispatchEvent(focus);
    win.dispatchEvent(new Event("pointerup"));
    expect(field.blurred).toBe(0);
    expect(doc.activeElement).toBe(field);
  });

  it("does nothing when a press gave no focus", () => {
    const { click } = setup();
    const span = el("SPAN");
    click(span, false);
    expect(span.blurred).toBe(0);
  });

  it("leaves focus that Tab gave alone until something is clicked", () => {
    setup();
    const button = el("BUTTON");
    doc.activeElement = button; // Tab
    expect(button.blurred).toBe(0);
  });

  it("keepsPointerFocus: only text entry, selects, arrow-key controls and marked controls", () => {
    expect(keepsPointerFocus({ tag: "BUTTON" })).toBe(false);
    expect(keepsPointerFocus({ tag: "INPUT", type: "checkbox" })).toBe(false);
    expect(keepsPointerFocus({ tag: "INPUT", type: "range" })).toBe(true);
    expect(keepsPointerFocus({ tag: "DIV", role: "slider" })).toBe(true);
    expect(keepsPointerFocus({ tag: "INPUT", type: "number" })).toBe(true);
    expect(keepsPointerFocus({ tag: "DIV", editable: true })).toBe(true);
    expect(keepsPointerFocus({ tag: "SELECT" })).toBe(true);
  });
});
