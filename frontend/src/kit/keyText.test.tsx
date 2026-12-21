// Keys in help strings are marked as `code`, as in Markdown, and drawn as key caps.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { HelpLines } from "./HoverScope";
import { KeyText, plainKeys } from "./keyText";

describe("key caps in help", () => {
  it("draws `X` as a key cap and leaves the rest as text", () => {
    expect(renderToStaticMarkup(<KeyText text="`Alt`-click locks · `Ctrl+T` transforms" />)).toBe('<kbd class="key">Alt</kbd>-click locks · <kbd class="key">Ctrl+T</kbd> transforms');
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
