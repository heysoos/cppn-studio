// Keys in help strings are marked as `code`, as in Markdown, and drawn as key caps.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { HelpLines } from "./HoverScope";
import { KeyText, plainKeys } from "./keyText";

describe("key caps in help", () => {
  it("draws `X` as a key cap and leaves the rest as text", () => {
    expect(renderToStaticMarkup(<KeyText text="`Alt`-click locks · `Ctrl+T` transforms" />)).toBe('<kbd class="key">Alt</kbd>-click locks · <kbd class="key">Ctrl+T</kbd> transforms');
  });

  it("a key cap right before punctuation sits tight against it, with no gap like a space", async () => {
    expect(renderToStaticMarkup(<KeyText text="the Marquee, `M`." />)).toBe('the Marquee, <kbd class="key" data-tight="">M</kbd>.');
    expect(renderToStaticMarkup(<KeyText text="`V`, `M`; `T`)" />)).toBe('<kbd class="key" data-tight="">V</kbd>, <kbd class="key" data-tight="">M</kbd>; <kbd class="key" data-tight="">T</kbd>)');
    // node's fs, typed here as the UI has no node types (Vitest empties CSS imports)
    const fs = (await import(/* @vite-ignore */ "node:fs/promises" as string)) as { readFile(p: URL, e: string): Promise<string> };
    const css = await fs.readFile(new URL("../styles/kit.css", import.meta.url), "utf8");
    expect(css).toMatch(/kbd\.key\[data-tight\]\s*\{[^}]*margin-right:\s*0/);
  });

  it("is plain text for screen readers and aria-labels", () => {
    expect(plainKeys("Move · `V`")).toBe("Move · V");
  });

  it("is how the help bar draws the help and the keys line", () => {
    const html = renderToStaticMarkup(<HelpLines help={{ name: "Move", text: "Moves it; `Ctrl+T` transforms.", keys: "`V` · Drag moves" }} />);
    expect(html).toContain('<b>Move. </b>Moves it; <kbd class="key">Ctrl+T</kbd> transforms.');
    expect(html).toContain('<p class="help-keys"><kbd class="key">V</kbd> · Drag moves</p>');
  });
});
