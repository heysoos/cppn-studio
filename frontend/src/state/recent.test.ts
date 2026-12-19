import { describe, expect, it } from "vitest";
import { MAX_RECENT, parseRecent, remember, forget } from "./recent";

describe("recently used colours", () => {
  it("adds the newest first", () => {
    expect(remember(["#111111"], "#222222")).toEqual(["#222222", "#111111"]);
  });
  it("a colour used again moves to the front, once", () => {
    expect(remember(["#111111", "#222222", "#333333"], "#333333")).toEqual(["#333333", "#111111", "#222222"]);
  });
  it("compares colours without regard to case", () => {
    expect(remember(["#aabbcc"], "#AABBCC")).toEqual(["#aabbcc"]);
  });
  it("keeps only the newest few", () => {
    let list: string[] = [];
    for (let i = 0; i < MAX_RECENT + 5; i++) list = remember(list, "#" + String(i).padStart(6, "0"));
    expect(list).toHaveLength(MAX_RECENT);
    expect(list[0]).toBe("#" + String(MAX_RECENT + 4).padStart(6, "0"));
  });
  it("forgets one colour", () => {
    expect(forget(["#111111", "#222222"], "#111111")).toEqual(["#222222"]);
  });
  it("reads what was saved, ignoring anything that is not a colour", () => {
    expect(parseRecent('["#112233","nope",5,"#445566"]')).toEqual(["#112233", "#445566"]);
    expect(parseRecent("{bad")).toEqual([]);
    expect(parseRecent(null)).toEqual([]);
  });
});
