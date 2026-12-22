// The blend mode of the selected layer: a closed control the arrow keys step, and the list it opens. A group's
// begins with Pass through, greyed out while the group has to be one picture.
import { useEffect, useRef, useState } from "react";
import { PASS_THROUGH } from "../layers/tree";
import { ChevronIcon } from "./icons";
import { pretty } from "./controls";

/** The mode `by` steps from `value` in the list, over those that cannot be picked. */
export function stepMode(modes: readonly string[], value: string, by: 1 | -1): string {
  return modes[modes.indexOf(value) + by] ?? value;
}

export function BlendPicker({ value, modes, passThrough, onChange }: { value: string; modes: readonly string[]; /** A group's: whether it can pass through; undefined for any other layer. */ passThrough?: boolean; onChange: (mode: string) => void }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLUListElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    const blur = () => setOpen(false);
    window.addEventListener("pointerdown", away);
    window.addEventListener("blur", blur);
    return () => {
      window.removeEventListener("pointerdown", away);
      window.removeEventListener("blur", blur);
    };
  }, [open]);
  useEffect(() => {
    // within the list only: the panel around it stays where it is
    const [ul, at] = [list.current, list.current?.querySelector<HTMLElement>("[aria-selected=true]")];
    if (!ul || !at) return;
    if (at.offsetTop < ul.scrollTop) ul.scrollTop = at.offsetTop - 4;
    else if (at.offsetTop + at.offsetHeight > ul.scrollTop + ul.clientHeight) ul.scrollTop = at.offsetTop + at.offsetHeight - ul.clientHeight + 4;
  }, [open, value]);
  const pickable = passThrough ? [PASS_THROUGH, ...modes] : modes;
  const item = (mode: string, disabled = false) => (
    <li key={mode} role="none">
      <button
        type="button"
        role="option"
        tabIndex={-1}
        aria-selected={mode === value}
        disabled={disabled}
        onClick={() => {
          if (mode !== value) onChange(mode);
          setOpen(false);
          root.current?.querySelector("button")?.focus(); // the arrows go on from here
        }}
      >
        {pretty(mode)}
      </button>
    </li>
  );
  return (
    <div className="blend-picker" ref={root} data-keeps-focus>
      <button
        type="button"
        className="select blend-pick"
        role="combobox"
        aria-label="Blend mode"
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        onKeyDown={(e) => {
          if (e.ctrlKey || e.metaKey || e.altKey) return;
          if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            const next = stepMode(pickable, value, e.key === "ArrowDown" ? 1 : -1);
            if (next !== value) onChange(next);
          } else if (open && e.key === "Escape") setOpen(false);
          else return;
          e.preventDefault();
          e.stopPropagation();
        }}
      >
        <span>{pretty(value)}</span>
        <ChevronIcon />
      </button>
      {open && (
        <ul className="menu-list blend-list" role="listbox" aria-label="Blend mode" ref={list}>
          {passThrough !== undefined && (
            <>
              {item(PASS_THROUGH, !passThrough)}
              <li role="separator" className="menu-sep" />
            </>
          )}
          {modes.map((mode) => item(mode))}
        </ul>
      )}
    </div>
  );
}
