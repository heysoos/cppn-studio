import { afterEach, describe, expect, it, vi } from "vitest";
import { handleEngineData, onMessage } from "./socket";
import { useApp } from "../state/store";

describe("engine messages", () => {
  afterEach(() => vi.restoreAllMocks());

  it("skips a malformed message with a warning and keeps handling the later ones", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const seen: string[] = [];
    const off = onMessage((m) => seen.push(m.type));
    expect(() => handleEngineData("{not json")).not.toThrow();
    expect(warn).toHaveBeenCalledTimes(1);
    handleEngineData(JSON.stringify({ type: "export_cancelled" }));
    off();
    expect(seen).toEqual(["export_cancelled"]);
    expect(useApp.getState().message?.text).toBe("Export cancelled");
  });
});
