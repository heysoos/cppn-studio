// Pick one (or toggle several) of a few options, all visible at once.
// look "chips": a compact row; a swatch (plain colour) or a small picture beside the label.
// look "tiles": a grid of pictures with the label under each, for choices you judge by eye.
import type { ReactNode } from "react";
import type { ChoiceOption } from "../settings/spec";
import { clickKeys, helpAttrs } from "./help";

export type ChoiceItem<T extends string | number> = ChoiceOption<T> & { icon?: ReactNode; link?: string; dim?: boolean };

type Props<T extends string | number> = {
  options: readonly ChoiceItem<T>[];
  /** One value, or the values that are on when several can be. */
  value: T | readonly T[];
  onPick: (value: T) => void;
  /** Right-click: back to the default. */
  onReset?: () => void;
  look?: "chips" | "tiles";
  /** How many in a row. Without it chips share one row equally. */
  columns?: number;
  /** Tile pictures this wide for each unit of height. */
  label?: string;
  help?: string;
  /** Picking one starts the network again. */
  restarts?: boolean;
};

/** An image path or data URL is drawn to cover the box; anything else is a CSS background as it is. */
const asBackground = (p: string) => (/^(url\(|var\(|linear-|radial-|conic-|repeating-)/.test(p) ? p : `url("${p}") center / cover`);

export function Choice<T extends string | number>({ options, value, onPick, onReset, look = "chips", columns, label, help, restarts }: Props<T>) {
  const keys = clickKeys({ reset: !!onReset, restarts });
  const on = (v: T) => (Array.isArray(value) ? (value as readonly T[]).includes(v) : value === v);
  return (
    <div
      className={look === "tiles" ? "kit-tiles" : "kit-chips"}
      role="listbox"
      aria-label={label}
      aria-multiselectable={Array.isArray(value) || undefined}
      data-columns={columns}
      style={{ "--n": columns ?? options.length } as React.CSSProperties}
      {...helpAttrs(label, help, keys)}
      onContextMenu={(e) => {
        if (!onReset) return;
        e.preventDefault();
        onReset();
      }}
    >
      {options.map((o) => (
        <button
          type="button"
          role="option"
          key={String(o.value)}
          aria-selected={on(o.value)}
          data-dim={o.dim || undefined}
          data-link={o.link}
          onClick={() => onPick(o.value)}
          {...helpAttrs(o.help ? o.label : label, o.help ?? help, keys)}
        >
          {o.swatch !== undefined && <i className="kit-swatch" style={{ background: o.swatch }} />}
          {o.picture !== undefined && <i className="kit-picture" style={{ background: asBackground(o.picture) }} />}
          {o.icon !== undefined && <i className="kit-icon">{o.icon}</i>}
          <span>{o.label}</span>
        </button>
      ))}
    </div>
  );
}
