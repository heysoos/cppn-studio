// Keys in help strings are written as `code`, as in Markdown: "`Alt`-click locks", "`Ctrl+T`
// transforms". The help bar (and dialogs) draw them as key caps; aria-labels get them plain.
// Never write a key as "(B)"; each part of a keys line starts with a capital (docs/ui-style.md,
// rule 28; helpText.test.ts holds every help string to it).
import { Fragment } from "react";

/** Text with its `keys` drawn as key caps. */
export function KeyText({ text }: { text: string }) {
  const parts = text.split("`");
  return (
    <>
      {parts.map((part, i) =>
        i % 2 ? (
          <kbd key={i} className="key" data-tight={/^[.,;:!?)]/.test(parts[i + 1] ?? "") ? "" : undefined}>
            {part}
          </kbd>
        ) : (
          <Fragment key={i}>{part}</Fragment>
        ),
      )}
    </>
  );
}

/** The text with its key marks taken out. */
export const plainKeys = (text: string) => text.replaceAll("`", "");

