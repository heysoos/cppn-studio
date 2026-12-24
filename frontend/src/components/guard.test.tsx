// A part of the window that crashes says so in its own place and is logged; the rest stays.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { Guard } from "./Guard";
import { errorReporter, openViews } from "../net/errors";
import { useApp } from "../state/store";

describe("Guard", () => {
  it("shows what it holds, and a note in its place after a crash", () => {
    const guard = new Guard({ name: "Weights", children: <i>drawer</i> });
    expect(renderToStaticMarkup(<>{guard.render()}</>)).toBe("<i>drawer</i>");
    guard.state = Guard.getDerivedStateFromError();
    const html = renderToStaticMarkup(<>{guard.render()}</>);
    expect(html).toContain("Weights stopped working");
    expect(html).toContain("Try again");
    expect(html).not.toContain("drawer");
  });
});

describe("errorReporter", () => {
  it("sends each error once, with its stack", () => {
    const send = vi.fn();
    const report = errorReporter(send);
    const error = new TypeError("nope");
    report("Weights", error);
    report("Weights", error);
    expect(send).toHaveBeenCalledTimes(1);
    expect(send.mock.calls[0][0]).toMatchObject({ type: "ui_error", what: "Weights" });
    expect(send.mock.calls[0][0].error).toContain("TypeError: nope");
    expect(send.mock.calls[0][0].error).toContain("guard.test");
  });

  it("adds what was open and done just before", () => {
    const send = vi.fn();
    errorReporter(send, () => ({ build: "abc", view: "train tab", steps: ["undo"] }))("Weights", "nope");
    expect(send.mock.calls[0][0]).toEqual({ type: "ui_error", what: "Weights", error: "nope", build: "abc", view: "train tab", steps: ["undo"] });
  });

  it("says what is open", () => {
    useApp.setState({ doc: { layers: [{ id: "L", kind: "cppn" }] } as never, selectedId: "L", panelTab: "network", weightsOpen: true, weightsMode: "g", tool: "move" });
    expect(openViews()).toBe("network tab, cppn layer, move tool, weights drawer (gradients)");
    useApp.setState({ doc: { layers: [{ id: "L", kind: "pixels" }] } as never, weightsOpen: false });
    expect(openViews()).toBe("layer tab, pixels layer, move tool"); // Network and Train are for CPPN layers only
  });

  it("stops after a while, and leaves out the browser's resize notice", () => {
    const send = vi.fn();
    const report = errorReporter(send);
    report("window", "ResizeObserver loop completed with undelivered notifications.");
    expect(send).not.toHaveBeenCalled();
    for (let i = 0; i < 200; i++) report("window", `error ${i}`);
    expect(send).toHaveBeenCalledTimes(50);
  });
});
