import { describe, expect, it } from "vitest";
import { Pending } from "../net/pending";

describe("Pending", () => {
  it("allows one file dialog at a time and gives up cleanly when the connection drops", async () => {
    const picks = new Pending<string | null>();
    const first = picks.begin()!;
    expect(picks.begin()).toBeNull(); // a second click while the dialog is open does nothing
    picks.resolve(first.id + 1, "wrong.cppn"); // not this request's answer
    picks.resolve(first.id, "a.cppn");
    await expect(first.promise).resolves.toBe("a.cppn");
    const second = picks.begin()!;
    picks.cancel(null);
    await expect(second.promise).resolves.toBeNull();
    expect(picks.begin()).not.toBeNull();
  });
});
