// Replacing the document asks about unsaved work, and asks again if a run made the project unsaved
// while the file or the new size was being chosen.
import { beforeEach, describe, expect, it, vi } from "vitest";

const file = vi.hoisted(() => ({ chosen: () => {} }));
vi.mock("./net/socket", async (original) => ({ ...(await original<object>()), send: (m: object) => sent.push(m), pick: async () => (file.chosen(), "b.cppn") }));

import { newProject, openProject, replaceDocument, useUi } from "./actions";
import { useApp } from "./state/store";

let sent: object[] = [];
const unsaved = (dirty: boolean) => useApp.setState({ project: { path: "a.cppn", name: "a.cppn", dirty } });
const settle = () => new Promise((r) => setTimeout(r));
const made = { type: "new", width: 10, height: 10, dpi: 72, background: null } as const;

beforeEach(() => {
  sent = [];
  file.chosen = () => {};
  unsaved(false);
  useApp.setState({ transforming: false });
  useUi.setState({ dialog: null, confirm: null });
});

describe("replacing the document", () => {
  it("opens over a saved one without asking", async () => {
    await openProject();
    expect(sent).toEqual([{ type: "open", path: "b.cppn" }]);
  });
  it("asks once about unsaved work", async () => {
    unsaved(true);
    void openProject();
    await settle();
    expect(sent).toEqual([]);
    useUi.getState().confirm!.resolve(true);
    await settle();
    expect(sent).toHaveLength(1);
    expect(useUi.getState().confirm).toBeNull();
  });
  it.each([true, false])("asks when a run took a step while the file was chosen (discard: %s)", async (yes) => {
    file.chosen = () => unsaved(true);
    void openProject();
    await settle();
    expect(sent).toEqual([]);
    useUi.getState().confirm!.resolve(yes);
    await settle();
    expect(sent).toHaveLength(yes ? 1 : 0);
  });
  it("and while the new document's size was chosen", async () => {
    await newProject();
    expect(useUi.getState().dialog).toBe("new");
    unsaved(true);
    void replaceDocument(made);
    await settle();
    expect(sent).toEqual([]);
    useUi.getState().confirm!.resolve(true);
    await settle();
    expect(sent).toEqual([made]);
  });
});
