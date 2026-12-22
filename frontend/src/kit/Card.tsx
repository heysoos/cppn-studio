// A card that folds to one line: a coloured dot (its category), a small picture, a name, a short
// summary and a bar for its size. Click the line to open it; what is inside is its settings.
import type { ReactNode } from "react";
import { helpAttrs } from "./help";

type Props = {
  title: string;
  /** CSS colour of the dot: what kind of thing this is. */
  dot?: string;
  /** CSS background of the small picture. */
  thumb?: string;
  /** Drawn after the title, e.g. the anchor icon. */
  badge?: ReactNode;
  /** 0..1, drawn as a short bar; with its text beside it. */
  bar?: number;
  value?: string;
  open: boolean;
  onToggle: () => void;
  /** Right-click on the line. */
  onReset?: () => void;
  off?: boolean;
  link?: string;
  help?: string;
  /** The keys line: how to read and use the card. */
  keys?: string;
  /** Buttons at the end of the line; clicks on them do not fold the card. */
  actions?: ReactNode;
  children?: ReactNode;
};

export function Card({ title, dot, thumb, badge, bar, value, open, onToggle, onReset, off, link, help, keys, actions, children }: Props) {
  return (
    <div className="kit-card" data-open={open || undefined} data-off={off || undefined} data-link={link}>
      <div className="kit-card-head" role="button" tabIndex={0} aria-expanded={open} onClick={onToggle} onContextMenu={onReset && ((e) => (e.preventDefault(), onReset()))} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onToggle())} {...helpAttrs(title, help, keys ?? "Click to open or close")}>
        <svg className="kit-chev" viewBox="0 0 10 10" aria-hidden>
          <path d="M3 1.5 7 5 3 8.5" />
        </svg>
        {dot && <i className="kit-dot" style={{ background: dot }} />}
        {thumb && <i className="kit-thumb" style={{ background: thumb }} />}
        <span className="kit-card-title">{title}</span>
        {badge}
        {bar !== undefined && (
          <span className="kit-minibar">
            <i style={{ width: `${Math.max(0, Math.min(1, bar)) * 100}%` }} />
          </span>
        )}
        {value !== undefined && <span className="kit-card-value">{value}</span>}
        {actions && (
          <span className="kit-card-actions" onClick={(e) => e.stopPropagation()}>
            {actions}
          </span>
        )}
      </div>
      {open && children && <div className="kit-card-body">{children}</div>}
    </div>
  );
}

/** A label above its control, with an optional note on the right of the label. */
export function Block({ label, note, help, bare, children }: { label: string; note?: ReactNode; help?: string; bare?: boolean; children: ReactNode }) {
  return (
    <div className="kit-block" {...helpAttrs(label, help)}>
      {!bare && (
        <div className="kit-label">
          {label}
          {note !== undefined && <span>{note}</span>}
        </div>
      )}
      {children}
    </div>
  );
}
