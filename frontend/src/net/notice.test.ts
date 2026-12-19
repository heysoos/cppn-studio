import { describe, expect, it } from "vitest";
import { useApp } from "../state/store";

describe("engine notices", () => {
  it("show the message like an error and leave an export in progress alone", () => {
    useApp.setState({ message: null, exporting: { stage: "image", done: 1, total: 4 } });
    useApp.getState().receive({ type: "notice", message: "Autosave failed: disk full", kind: "error" });
    const state = useApp.getState();
    expect(state.message).toEqual({ text: "Autosave failed: disk full", kind: "error" });
    expect(state.exporting).toEqual({ stage: "image", done: 1, total: 4 });
  });
});
