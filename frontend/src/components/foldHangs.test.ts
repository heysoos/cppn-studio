import { describe, expect, it } from "vitest";

// Rule 22: opening a fold on a floating bar moves nothing already on the bar. The bars are
// max-content wide and centred, so a fold in their flow widens them and shifts every control;
// the fold row has to hang under the bar, out of its flow.
// vitest stubs CSS imports, so the stylesheet is read from disk (no Node types in this project)
const fs: { readFileSync(p: URL, enc: string): string } = await import(/* @vite-ignore */ "node:" + "fs");
const css = fs.readFileSync(new URL("../styles/app.css", import.meta.url), "utf8").replace(/\r\n/g, "\n");

function rule(selector: string): string {
  const at = css.indexOf(`\n${selector} {`);
  expect(at, `${selector} rule in app.css`).toBeGreaterThanOrEqual(0);
  return css.slice(at, css.indexOf("}", at));
}

describe("fold rows on the floating bars", () => {
  it("hang under the bar, out of its flow", () => {
    const r = rule(".brush-more-row");
    expect(r).toMatch(/position:\s*absolute/);
    expect(r).toMatch(/top:\s*calc\(100% - 1px\)/);
    expect(r).not.toMatch(/flex-basis/);
  });
});
