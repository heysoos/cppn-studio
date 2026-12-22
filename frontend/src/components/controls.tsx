// Small unstyled-by-default controls. All look comes from tokens in src/themes via styles/app.css.
import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { newGestureId, useApp } from "../state/store";
import { clickKeys, dragKeys, helpAttrs } from "../kit/help";
import { useFold } from "../kit/fold";
import { useMovable } from "../kit/move";
import { LockIcon } from "./icons";
import { MeterDrag, MeterScrub, scrubStepFor, type ScrubStep } from "../kit/meterDrag";
import { enterOpensTyping, typedValue } from "./meterEdit";

/** Inside a compact bar (brush, Character) meters scrub: a relative drag, a step per pixel. */
export const CompactMeters = createContext(false);

const SEND_EVERY_MS = 50;

type SliderProps = {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  /** Shown and typed in these units; e.g. 100 turns 0..1 into a percentage. */
  displayScale?: number;
  digits?: number;
  suffix?: string;
  log?: boolean;
  onChange: (value: number, gesture: string) => void;
  /** The value under the pointer during a drag, then null, for a picture that follows it (with commitOnRelease). */
  onDrag?: (value: number | null) => void;
  /** Right-click puts the value back to this. */
  resetTo?: number;
  /** Alt-click locks the value against Randomise, under this key. */
  lockKey?: string;
  /** Show the value while dragging but only send it on release (for edits that rebuild a network). */
  commitOnRelease?: boolean;
  /** Shown in the help bar under the canvas while the mouse is over it (see kit/HoverScope). */
  help?: string;
  /** A new value starts the network again: the keys line says so. */
  restarts?: boolean;
  /** Highlights everything else with the same link while hovered. */
  link?: string;
  /** A CSS background along the bottom of the row: what each value looks like (e.g. hue). */
  strip?: string;
  /** A small picture before the name. */
  icon?: ReactNode;
  /** In a compact bar: the step per pixel of a scrub, in the meter's units (default: kit/meterDrag scrubStepFor). */
  scrubStep?: number | ScrubStep;
};

/**
 * A one-line "meter": name on the left, value on the right, and a faint fill behind the row
 * showing where the value sits in its range. Drag anywhere on the row to change it: the knob
 * follows the pointer from the first pixel (Shift for fine); a press on the track jumps there
 * (kit/meterDrag). In a compact bar (CompactMeters) the drag scrubs instead: relative, a step per
 * pixel, the knob showing the value without following the pointer. Click the number to type, right-click to reset, Alt-click to lock. One drag is one
 * undo step, sent at most every 50 ms.
 */
export function Slider({ label, value, min, max, step, displayScale = 1, digits = 2, suffix = "", log = false, onChange, onDrag, resetTo, lockKey, commitOnRelease, help, restarts, link, strip, icon, scrubStep }: SliderProps) {
  const gesture = useRef("");
  const pending = useRef<number | null>(null);
  const timer = useRef(0);
  const lastSent = useRef(0);
  const drag = useRef<{ id: number; move: (x: number, shift: boolean) => number | null } | null>(null);
  const compact = useContext(CompactMeters);
  const moved = useRef(false);
  // the press was on the number: pointer capture makes the click's target the row, so remember it
  const pressedValue = useRef(false);
  const [local, setLocal] = useState<number | null>(null);
  const [typing, setTypingState] = useState<string | null>(null);
  const opened = useRef("");
  const setTyping = (text: string | null) => {
    if (text !== null) opened.current = text;
    setTypingState(text);
  };
  const locked = useApp((s) => (lockKey ? !!s.locks[lockKey] : false));

  const clampV = (v: number) => Math.min(max, Math.max(min, v));
  const toPos = (v: number) => (log ? Math.log(clampV(v) / min) / Math.log(max / min) : (clampV(v) - min) / (max - min));
  const fromPos = (p: number) => (log ? min * Math.pow(max / min, p) : min + p * (max - min));
  const snap = (v: number) => (step ? Math.round(v / step) * step : v);
  const format = (v: number) => {
    const shown = v * displayScale;
    if (shown !== 0 && Math.abs(shown) < 10 ** -digits) return shown.toExponential(1);
    return String(Number(shown.toFixed(digits)));
  };

  const flush = () => {
    window.clearTimeout(timer.current);
    timer.current = 0;
    if (pending.current === null) return;
    lastSent.current = Date.now();
    onChange(pending.current, gesture.current);
    pending.current = null;
  };
  const queue = (v: number) => {
    setLocal(v);
    onDrag?.(v);
    pending.current = v;
    if (commitOnRelease) return;
    const wait = SEND_EVERY_MS - (Date.now() - lastSent.current);
    if (wait <= 0) flush();
    else if (!timer.current) timer.current = window.setTimeout(flush, wait);
  };
  useEffect(() => () => window.clearTimeout(timer.current), []);

  const shown = local ?? value;
  const commitTyped = () => {
    if (typing === null) return;
    const v = typedValue(typing, opened.current, displayScale);
    setTyping(null);
    if (v !== null) onChange(clampV(v), newGestureId());
  };

  return (
    <div
      className="meter-row"
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={shown}
      data-locked={locked || undefined}
      data-dragging={local !== null || undefined}
      data-default={resetTo !== undefined || undefined}
      style={{ "--f": toPos(shown).toFixed(4), ...(resetTo !== undefined && { "--d": toPos(resetTo).toFixed(4) }) } as React.CSSProperties}
      {...helpAttrs(label, help, dragKeys({ reset: resetTo !== undefined, lock: !!lockKey, restarts }))}
      data-link={link}
      onPointerDown={(e) => {
        pressedValue.current = false;
        if (e.button !== 0 || e.altKey || (e.target as HTMLElement).tagName === "INPUT") return;
        const r = e.currentTarget.getBoundingClientRect();
        const onValue = !!(e.target as HTMLElement).closest(".meter-value");
        moved.current = false;
        pressedValue.current = onValue;
        e.currentTarget.setPointerCapture(e.pointerId);
        if (compact) {
          const stepAt = typeof scrubStep === "number" ? () => scrubStep : (scrubStep ?? scrubStepFor({ min, max, log, digits, displayScale }));
          const sc = new MeterScrub(clampV(value), stepAt, min, max, { x: e.clientX, onValue });
          drag.current = { id: e.pointerId, move: (x, shift) => sc.move(x, shift) };
          return;
        }
        const m = new MeterDrag({ left: r.left, width: r.width, top: r.top, bottom: r.bottom }, toPos(value), { x: e.clientX, y: e.clientY, onValue });
        drag.current = { id: e.pointerId, move: (x, shift) => { const p = m.move(x, shift); return p === null ? null : fromPos(p); } };
        if (m.start !== null) {
          moved.current = true;
          gesture.current = newGestureId();
          queue(clampV(snap(fromPos(m.start))));
        }
      }}
      onPointerMove={(e) => {
        const d = drag.current;
        if (!d || d.id !== e.pointerId) return;
        const first = !moved.current;
        const v = d.move(e.clientX, e.shiftKey);
        if (v === null) return;
        if (first) {
          moved.current = true;
          gesture.current = newGestureId();
        }
        queue(clampV(snap(v)));
      }}
      onPointerUp={(e) => {
        if (drag.current?.id !== e.pointerId) return;
        drag.current = null;
        onDrag?.(null);
        flush();
        setLocal(null);
      }}
      onPointerCancel={() => {
        drag.current = null;
        onDrag?.(null);
        flush();
        setLocal(null);
      }}
      onClick={(e) => {
        if (moved.current) {
          moved.current = false;
          return;
        }
        if (e.altKey && lockKey) return useApp.getState().toggleLock(lockKey);
        if (e.ctrlKey || e.metaKey || pressedValue.current || (e.target as HTMLElement).closest(".meter-value")) setTyping(format(value));
      }}
      onContextMenu={(e) => {
        e.preventDefault();
        if (resetTo !== undefined && resetTo !== value) onChange(resetTo, newGestureId());
      }}
      onKeyDown={(e) => {
        if (typing !== null) return;
        const dir = e.key === "ArrowRight" || e.key === "ArrowUp" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -1 : 0;
        if (dir) {
          e.preventDefault();
          onChange(clampV(snap(fromPos(Math.min(1, Math.max(0, toPos(value) + dir * (e.shiftKey ? 0.002 : 0.02)))))), `key-${label}`);
        } else if (e.key === "Enter" && enterOpensTyping(useApp.getState())) setTyping(format(value));
      }}
    >
      {strip && <span className="meter-strip" style={{ background: strip }} />}
      <span className="meter-name">
        {locked && <i className="lock-pip" aria-label="Locked" />}
        {icon}
        {label}
      </span>
      {typing !== null ? (
        <input
          className="meter-edit"
          autoFocus
          value={typing}
          onFocus={(e) => e.target.select()}
          onChange={(e) => setTyping(e.target.value)}
          onBlur={commitTyped}
          onKeyDown={(e) => {
            if (e.key === "Enter") commitTyped();
            if (e.key === "Escape") setTyping(null);
            e.stopPropagation();
          }}
        />
      ) : (
        <span className="meter-value">
          {format(shown)}
          {suffix}
        </span>
      )}
    </div>
  );
}

type NumberFieldProps = { value: number; digits?: number; suffix?: string; label?: string; onCommit: (value: number) => void; resetTo?: number };

/** A number you type; committed on Enter or when focus leaves, reverted on Escape or bad input. */
export function NumberField({ value, digits = 2, suffix = "", label, onCommit, resetTo }: NumberFieldProps) {
  const format = (v: number) => String(Number(v.toFixed(digits)));
  const [text, setText] = useState<string | null>(null);
  const commit = () => {
    if (text === null) return;
    const v = Number(text);
    setText(null);
    if (text.trim() !== "" && Number.isFinite(v) && format(v) !== format(value)) onCommit(v);
  };
  const input = (
    <span
      className="number"
      title={resetTo !== undefined ? "Right-click to reset" : undefined}
      onContextMenu={(e) => {
        if (resetTo === undefined) return;
        e.preventDefault();
        if (resetTo !== value) onCommit(resetTo);
      }}
    >
      <input
        type="text"
        inputMode="decimal"
        value={text ?? format(value)}
        onFocus={(e) => e.target.select()}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          if (e.key === "Escape") {
            setText(null);
            requestAnimationFrame(() => (e.target as HTMLInputElement).blur());
          }
          e.stopPropagation();
        }}
      />
      {suffix && <span className="number-suffix">{suffix}</span>}
    </span>
  );
  if (!label) return input;
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {input}
    </label>
  );
}

type TextFieldProps = { label?: string; value: string; placeholder?: string; onCommit: (value: string) => void };

export function TextField({ label, value, placeholder, onCommit }: TextFieldProps) {
  const [text, setText] = useState<string | null>(null);
  const commit = () => {
    if (text !== null && text !== value) onCommit(text);
    setText(null);
  };
  const input = (
    <input
      className="text"
      type="text"
      value={text ?? value}
      placeholder={placeholder}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") (e.target as HTMLInputElement).blur();
        if (e.key === "Escape") {
          setText(null);
          requestAnimationFrame(() => (e.target as HTMLInputElement).blur());
        }
        e.stopPropagation();
      }}
    />
  );
  if (!label) return input;
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {input}
    </label>
  );
}

type SelectProps<T extends string> = { label?: string; value: T; options: readonly (T | { value: T; label: string })[]; onChange: (value: T) => void };

export function Select<T extends string>({ label, value, options, onChange }: SelectProps<T>) {
  const select = (
    <select className="select" value={value} onChange={(e) => onChange(e.target.value as T)}>
      {options.map((o) => {
        const opt = typeof o === "string" ? { value: o, label: pretty(o) } : o;
        return (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        );
      })}
    </select>
  );
  if (!label) return select;
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {select}
    </label>
  );
}

export function pretty(name: string): string {
  const text = name.replace(/[_-]/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

type SegmentedProps<T extends string | number> = { label?: string; value: T; options: readonly { value: T; label: string; help?: string; keys?: string; icon?: ReactNode }[]; onChange: (value: T) => void; resetTo?: T; help?: string };

/** A row of mutually exclusive choices, all visible at once. */
export function Segmented<T extends string | number>({ label, value, options, onChange, resetTo, help }: SegmentedProps<T>) {
  const control = (
    <div
      className="segmented"
      {...helpAttrs(label, help)}
      role="tablist"
      onContextMenu={(e) => {
        if (resetTo === undefined) return;
        e.preventDefault();
        if (resetTo !== value) onChange(resetTo);
      }}
    >
      {options.map((o) => (
        <button type="button" role="tab" key={String(o.value)} aria-selected={o.value === value} onClick={() => onChange(o.value)} {...(o.help ? helpAttrs(o.label, o.help, o.keys) : {})}>
          {o.icon}
          {o.label}
        </button>
      ))}
    </div>
  );
  if (!label) return control;
  return (
    <div className="field">
      <span className="field-label">{label}</span>
      {control}
    </div>
  );
}

export function Toggle({ label, checked, onChange, resetTo, help, restarts }: { label: string; checked: boolean; onChange: (checked: boolean) => void; resetTo?: boolean; help?: string; restarts?: boolean }) {
  return (
    <label
      className="toggle"
      {...helpAttrs(label, help, clickKeys({ reset: resetTo !== undefined, restarts }))}
      onContextMenu={(e) => {
        if (resetTo === undefined) return;
        e.preventDefault();
        if (resetTo !== checked) onChange(resetTo);
      }}
    >
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>{label}</span>
    </label>
  );
}

type ButtonProps = { children: ReactNode; onClick: () => void; kind?: "plain" | "primary" | "danger"; disabled?: boolean; title?: string; help?: string; restarts?: boolean };

export function Button({ children, onClick, kind = "plain", disabled, title, help, restarts }: ButtonProps) {
  return (
    <button type="button" className={`button button-${kind}`} onClick={onClick} disabled={disabled} title={help ? undefined : title} {...helpAttrs(undefined, help ?? title, clickKeys({ restarts }))}>
      {children}
    </button>
  );
}

/** `title` names the button (bold in the help bar); `keys` is its keys line, keys written `Ctrl+D`. */
export function IconButton({ children, onClick, title, active, disabled, help, keys }: { children: ReactNode; onClick: () => void; title: string; active?: boolean; disabled?: boolean; help?: string; keys?: string }) {
  return (
    <button type="button" className="icon-button" data-active={active || undefined} onClick={onClick} aria-label={title} disabled={disabled} {...(keys ? helpAttrs(title, help ?? "", keys) : helpAttrs(undefined, help ?? title))}>
      {children}
    </button>
  );
}

/** A padlock that keeps one setting as it is when Randomise runs. */
export function LockButton({ lockKey, what }: { lockKey: string; what: string }) {
  const locked = useApp((s) => !!s.locks[lockKey]);
  const toggle = useApp((s) => s.toggleLock);
  return (
    <button
      type="button"
      className="icon-button lock-button"
      data-active={locked || undefined}
      {...helpAttrs(locked ? "Locked" : "Lock", locked ? `${what} is locked: Randomise and presets leave it alone. Click to unlock.` : `Lock ${what.toLowerCase()} so Randomise and presets leave it alone.`)}
      aria-pressed={locked}
      onClick={() => toggle(lockKey)}
    >
      <LockIcon open={!locked} />
    </button>
  );
}

/** A titled part of a panel. The heading folds it; rarely used sections start folded. */
/** `help` says what the section is for; it shows in the help bar when the heading is pointed at. */
/** `fixed`: the section sits on a rail, which picks it; it has a plain heading and never folds. */
/** Two sliders that belong together, side by side; one above the other when the panel is narrow. */
export function Pair({ children }: { children: ReactNode }) {
  return <div className="meter-pair">{children}</div>;
}

export function Section({ title, children, actions, folded = false, help, fixed = false, icon }: { title: string; children: ReactNode; actions?: ReactNode; folded?: boolean; help?: string; fixed?: boolean; icon?: ReactNode }) {
  const [open, toggle] = useFold(title, folded);
  if (fixed)
    return (
      <section className="section">
        <header className="section-head">
          <h3>
            {icon}
            {title}
          </h3>
          {actions}
        </header>
        {children}
      </section>
    );
  return (
    <section className="section" data-folded={!open || undefined}>
      <header className="section-head">
        <button type="button" className="section-fold" aria-expanded={open} onClick={toggle} {...(help ? helpAttrs(title, help, open ? "Click folds it away" : "Click opens it") : helpAttrs(title, open ? "Click to fold this section away." : "Click to open this section."))}>
          <svg className="section-chev" viewBox="0 0 10 10" aria-hidden>
            <path d="M3 1.5 7 5 3 8.5" />
          </svg>
          <h3>
            {icon}
            {title}
          </h3>
        </button>
        {open && actions}
      </header>
      {open && children}
    </section>
  );
}

export function Dialog({ title, children, footer, onClose }: { title: string; children: ReactNode; footer: ReactNode; onClose: () => void }) {
  const win = useMovable(`dialog:${title}`);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="scrim" onPointerDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="dialog" role="dialog" aria-label={title} ref={win.ref} style={win.style}>
        <h2 {...win.handle}>{title}</h2>
        <div className="dialog-body">{children}</div>
        <footer className="dialog-foot">{footer}</footer>
      </div>
    </div>
  );
}
