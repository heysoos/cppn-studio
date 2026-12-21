// Info toasts close on a click or by themselves; only an error has a Dismiss button.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ToastBox } from "./Toast";

describe("the toast", () => {
  it("an info toast has no Dismiss button; it closes on click", () => {
    const html = renderToStaticMarkup(<ToastBox message={{ text: "Saved `Ctrl+S`.", kind: "info" }} onClose={() => {}} />);
    expect(html).not.toContain("Dismiss");
    expect(html).not.toContain("<button");
    expect(html).toContain('data-kind="info"');
    expect(html).toContain("data-help-name");
  });

  it("an error keeps its Dismiss button", () => {
    const html = renderToStaticMarkup(<ToastBox message={{ text: "could not open t.cppn", kind: "error" }} onClose={() => {}} />);
    expect(html).toContain(">Dismiss<");
    expect(html).toContain('role="alert"');
  });
});
