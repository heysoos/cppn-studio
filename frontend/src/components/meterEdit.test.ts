// A meter's typed field: what it commits, and when Enter opens it.
import { describe, expect, it } from "vitest";
import { enterOpensTyping, typedValue } from "./meterEdit";

describe("a meter's typed field", () => {
  it("commits a changed number, in the meter's units", () => {
    expect(typedValue("150", "167.9", 100)).toBe(1.5);
    expect(typedValue(" 48 pt", "80.7", 1)).toBe(48);
  });
  it("commits nothing when left as it opened: a stale value never overwrites a newer one", () => {
    // opened at 167.9% before the transform box baked the scale into the type, then focus left
    expect(typedValue("167.9", "167.9", 100)).toBeNull();
  });
  it("commits nothing for an empty or unreadable entry", () => {
    expect(typedValue("", "10", 1)).toBeNull();
    expect(typedValue("abc", "10", 1)).toBeNull();
  });
  it("does not open on the Enter that applies the transform box", () => {
    expect(enterOpensTyping({ transforming: true })).toBe(false);
    expect(enterOpensTyping({ transforming: false })).toBe(true);
  });
});
