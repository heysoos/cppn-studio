import { describe, expect, it } from "vitest";

// Rule 18: at the narrowest panel the choices of "Aim for" on a goal's card fit on one line. Their
// rules once named a class the card no longer had, so the label kept its full column and they wrapped.
const fs: { readFileSync(p: URL, enc: string): string } = await import(/* @vite-ignore */ "node:" + "fs");
const read = (path: string) => fs.readFileSync(new URL(path, import.meta.url), "utf8").replace(/\r\n/g, "\n");

describe("a goal's card at the narrowest panel", () => {
  it("gives its choices the room of a narrower label", () => {
    const narrow = /@container \(max-width: 260px\) \{\n([\s\S]*?)\n\}/.exec(read("../styles/kit.css"))![1];
    expect(narrow).toMatch(/\.kit-goal-settings \.field \{\s*grid-template-columns: 62px/);
    expect(narrow).toMatch(/\.kit-goal-settings \.segmented button \{\s*padding: 0 2px/);
    expect(read("./TrainTab.tsx")).toContain('className="kit-goal-settings"');
  });
});
