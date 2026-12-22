// The one colour picker: a saturation/value square, a hue strip, an eyedropper, hex, the Recent row, and
// H/S/V sliders folded away. Everything that has a colour opens it. It edits live; Enter applies, Esc
// goes back to the colour from before. While it is open nothing behind it gets a key, and Alt is its
// eyedropper: press and drag, and the colour follows the pointer.
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Button, CompactMeters, Section, Slider } from "../components/controls";
import { CloseIcon } from "../components/icons";
import { EYEDROPPER_CURSOR } from "../cursors";
import { Icon } from "../effects/icons";
import { helpAttrs } from "../kit/help";
import { KeyText } from "../kit/keyText";
import { useMovable } from "../kit/move";
import { dropColour, rememberColours, useRecentColours } from "../state/recent";
import { newGestureId, useApp, type Eyedropper } from "../state/store";
import { hsvToHex, parseHex } from "./colour";
import { canvasReader, colourUnder, screenDropper, showLoupe, useLoupe } from "./eyedropper";
import { followHsv, hueAt, hueStripCss, svAt, svSquareCss, type HSV } from "./picker";

/** A small window over a barely dimmed canvas: a press outside it cancels and does nothing else.
 * `ownKeys`: whoever opens it handles Enter and Esc. `picking`: the pointer is an eyedropper. */
export function Shell({ title, name, tabs, onCancel, onUse, children, side, compact, ownKeys, scrim, picking }: { title: string; name: string; tabs?: React.ReactNode; onCancel: () => void; onUse: () => void; children: React.ReactNode; side?: React.ReactNode; compact?: boolean; ownKeys?: boolean; scrim?: React.Ref<HTMLDivElement>; picking?: boolean }) {
  const win = useMovable(name);
  useEffect(() => {
    if (ownKeys) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCancel();
      else if (e.key === "Enter" && !(e.target instanceof HTMLInputElement)) onUse();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });
  const onScrimDown = (e: React.PointerEvent) => {
    if (e.target !== e.currentTarget) return;
    e.preventDefault();
    const swallow = (c: MouseEvent) => {
      c.stopPropagation();
      c.preventDefault();
    };
    window.addEventListener("click", swallow, { capture: true, once: true });
    window.setTimeout(() => window.removeEventListener("click", swallow, true), 400);
    onCancel();
  };
  return (
    <div className="scrim scrim-faint" ref={scrim} data-picking={picking || undefined} style={picking ? { cursor: EYEDROPPER_CURSOR } : undefined} onPointerDown={onScrimDown}>
      <div className={compact ? "pw pw-compact" : "pw"} role="dialog" aria-label={title} aria-modal="true" tabIndex={-1} ref={win.ref} style={win.style}>
        <div className="pw-head" {...win.handle}>
          {title}
          {tabs}
          <button type="button" className="pw-x" aria-label="Close" onClick={onCancel} {...helpAttrs("Close", "Closes without applying.", "`Esc`")}>
            <CloseIcon />
          </button>
        </div>
        <div className="pw-body">
          <div className="pw-main">{children}</div>
          {side && <div className="pw-prev">{side}</div>}
        </div>
        <div className="pw-foot">
          <span className="pw-keys">
            <KeyText text="`Enter`: apply · `Esc`: cancel" />
          </span>
          <Button onClick={onCancel}>Cancel</Button>
          <Button kind="primary" onClick={onUse}>
            Apply
          </Button>
        </div>
      </div>
    </div>
  );
}

/** A pointer drag on a picker area: capture on press, the value under the pointer from the first pixel. */
function dragArea(at: (box: DOMRect, x: number, y: number) => void) {
  return {
    onPointerDown: (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      e.currentTarget.focus({ preventScroll: true });
      at(e.currentTarget.getBoundingClientRect(), e.clientX, e.clientY);
    },
    onPointerMove: (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) at(e.currentTarget.getBoundingClientRect(), e.clientX, e.clientY);
    },
  };
}

/** The colours used lately, newest first: click takes one, right-click forgets it. */
export function RecentColours({ value, onPick, always }: { value: string; onPick: (hex: string) => void; /** show the row with none yet */ always?: boolean }) {
  const recent = useRecentColours();
  if (!recent.length && !always) return null;
  return (
    <div className="pw-recent" role="listbox" aria-label="Recent">
      <span className="pw-recent-head">Recent{!recent.length && <span className="pw-recent-none"> · none</span>}</span>
      {recent.map((c) => (
        <button
          key={c}
          type="button"
          role="option"
          aria-selected={c === value.toLowerCase()}
          aria-label={c}
          style={{ background: c }}
          onClick={() => onPick(c)}
          onContextMenu={(e) => {
            e.preventDefault();
            dropColour(c);
          }}
          {...helpAttrs(c, "A colour used lately.", "Click sets the colour · Right-click forgets it")}
        />
      ))}
    </div>
  );
}

/** The hex field. A whole colour shows as it is typed; Enter applies the window (see ColourPicker). */
function HexField({ value, onChange, commit }: { value: string; onChange: (hex: string) => void; commit: React.MutableRefObject<() => boolean> }) {
  const [text, setText] = useState<string | null>(null);
  /** Take what is typed; false when it is no colour (the field goes back to the one there is). */
  commit.current = () => {
    if (text === null) return true;
    const hex = parseHex(text);
    setText(null);
    if (hex) onChange(hex);
    return !!hex;
  };
  return (
    <label className="field">
      <span className="field-label">Hex</span>
      <input
        className="text cp-hex"
        type="text"
        spellCheck={false}
        value={text ?? value}
        onFocus={(e) => e.target.select()}
        onChange={(e) => {
          setText(e.target.value);
          const typed = e.target.value.trim();
          const hex = typed.replace("#", "").length === 6 ? parseHex(typed) : null; // three digits may be half of six
          if (hex) onChange(hex);
        }}
        onBlur={() => commit.current()}
      />
    </label>
  );
}

/** The colour under the eyedropper, beside the pointer. Where none can be read it keeps the last and says so. */
export function LoupeChip() {
  const loupe = useLoupe((s) => s.loupe);
  if (!loupe) return null;
  const { x, y, hex, read } = loupe;
  const left = x + 118 > window.innerWidth ? x - 112 : x + 18;
  const top = y + 48 > window.innerHeight ? y - 42 : y + 18;
  return createPortal(
    <div className="cp-loupe" data-unread={!read || undefined} style={{ left, top }}>
      <i style={hex ? { background: hex } : undefined} />
      {read ? hex : "No colour"}
    </div>,
    document.body,
  );
}

/** The eyedropper while the picker is open: held Alt, or `arm()` for one press. */
function useEyedropper(scrim: React.RefObject<HTMLDivElement>, dropper: Eyedropper, value: string, live: boolean) {
  const [alt, setAlt] = useState(false);
  const [once, setOnce] = useState(false);
  const [dragging, setDragging] = useState(false);
  const now = useRef({ dropper, value, once, live });
  now.current = { dropper, value, once, live };
  const cancelDrag = useRef<() => boolean>(() => false);

  useEffect(() => {
    let drag: { id: number; hex: string; frame: number; x: number; y: number; before: string } | null = null;
    const read = () => {
      if (!drag) return;
      cancelAnimationFrame(drag.frame);
      drag.frame = 0;
      const hex = colourUnder(drag.x, drag.y);
      if (hex && hex !== drag.hex) {
        drag.hex = hex;
        now.current.dropper.pick(hex, false);
      }
      showLoupe({ x: drag.x, y: drag.y, hex: drag.hex, read: !!hex });
    };
    const finish = () => {
      if (!drag) return;
      const { id, frame } = drag;
      drag = null;
      cancelAnimationFrame(frame);
      if (scrim.current?.hasPointerCapture(id)) scrim.current.releasePointerCapture(id);
      canvasReader()?.end();
      showLoupe(null);
      setDragging(false);
      setOnce(false);
    };
    /** Esc in a drag: the colour from before the press. False when there is no drag. */
    cancelDrag.current = () => {
      if (!drag) return false;
      const { before } = drag;
      finish();
      now.current.dropper.pick(before, true);
      return true;
    };
    const stop = (e: Event) => {
      e.preventDefault();
      e.stopPropagation();
    };
    const down = (e: PointerEvent) => {
      if (drag) return stop(e);
      if (e.button !== 0 || !(e.altKey || now.current.once)) return;
      stop(e);
      scrim.current?.setPointerCapture(e.pointerId);
      const before = now.current.value;
      drag = { id: e.pointerId, hex: before, frame: 0, x: e.clientX, y: e.clientY, before };
      setDragging(true);
      canvasReader()?.begin(now.current.live);
      read();
    };
    const move = (e: PointerEvent) => {
      setAlt(e.altKey); // pressed or let go while another window had the keys
      if (!drag || e.pointerId !== drag.id) return;
      if (!(e.buttons & 1)) return finish(); // let go where the window could not see it
      [drag.x, drag.y] = [e.clientX, e.clientY];
      if (!drag.frame) drag.frame = requestAnimationFrame(read); // one read a frame, however fast the pointer reports
    };
    const up = (e: PointerEvent) => {
      if (!drag || e.pointerId !== drag.id) return;
      if (e.type === "pointerup") {
        if (e.button !== 0) return;
        [drag.x, drag.y] = [e.clientX, e.clientY];
        read();
      }
      finish();
    };
    const mouse = (e: MouseEvent) => {
      if (drag) stop(e); // the press takes no focus and clicks nothing
    };
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Alt") return;
      e.preventDefault(); // or the browser's menu takes the keys
      setAlt(e.type === "keydown");
    };
    const blur = () => setAlt(false); // the key may be let go in another window
    window.addEventListener("pointerdown", down, true);
    window.addEventListener("pointermove", move, true);
    window.addEventListener("pointerup", up, true);
    window.addEventListener("pointercancel", up, true);
    window.addEventListener("mousedown", mouse, true);
    window.addEventListener("keydown", key, true);
    window.addEventListener("keyup", key, true);
    window.addEventListener("blur", blur);
    return () => {
      finish();
      window.removeEventListener("pointerdown", down, true);
      window.removeEventListener("pointermove", move, true);
      window.removeEventListener("pointerup", up, true);
      window.removeEventListener("pointercancel", up, true);
      window.removeEventListener("mousedown", mouse, true);
      window.removeEventListener("keydown", key, true);
      window.removeEventListener("keyup", key, true);
      window.removeEventListener("blur", blur);
    };
  }, [scrim]);

  return { armed: alt || once || dragging, once, dragging, arm: setOnce, cancelDrag };
}

/** The picker window for one colour ("#rrggbb"). `onChange` gets every colour on the way; cancelling
 * gives it the colour from before. `live`: the colour changes nothing on the canvas, so the
 * eyedropper may follow the canvas as it changes. */
export function ColourPicker({ title, value, onChange, onClose, live = false }: { title: string; value: string; onChange: (hex: string) => void; onClose: () => void; live?: boolean }) {
  const scrim = useRef<HTMLDivElement>(null);
  const touched = useRef(false);
  const original = useRef(value);
  if (!touched.current) original.current = value; // an undo that lands just after opening is not ours to take back
  // the hue (and saturation) kept while the colour is grey or black, so dragging through them loses nothing
  const kept = useRef<HSV>([0, 0, 0]);
  kept.current = followHsv(kept.current, value);
  const [h, s, v] = kept.current;
  const set = (hex: string) => {
    if (hex === value) return;
    touched.current = true;
    onChange(hex);
  };
  const put = (hh: number, ss: number, vv: number) => {
    kept.current = [hh, ss, vv];
    set(hsvToHex(hh, ss, vv));
  };
  const commitHex = useRef(() => true);
  const cancel = () => {
    set(original.current);
    onClose();
  };
  const apply = () => {
    if (!commitHex.current()) return; // not a colour: the field goes back, the window stays
    onClose();
  };
  const latest = useRef({ cancel, apply, set });
  latest.current = { cancel, apply, set };

  const dropper = useEyedropper(scrim, { pick: set }, value, live);
  const dragging = useRef(false);
  dragging.current = dropper.dragging;
  const screen = useRef<AbortController | null>(null);
  const pickOnScreen = () => {
    const picker = screenDropper();
    if (dropper.once || !picker) return dropper.arm(!dropper.once);
    const asked = (screen.current = new AbortController());
    picker
      .open({ signal: asked.signal })
      .then((r) => {
        const hex = parseHex(r.sRGBHex);
        if (hex && !asked.signal.aborted) latest.current.set(hex);
      })
      .catch((e: { name?: string }) => {
        // Esc in it is AbortError; anything else: this window has none after all, so pick inside the app
        if (e?.name !== "AbortError" && !asked.signal.aborted) dropper.arm(true);
      });
  };

  // a colour that was applied joins the Recent row
  const shown = useRef(value);
  shown.current = value;
  useEffect(() => () => void (touched.current && shown.current !== original.current && rememberColours(shown.current)), []);

  useLayoutEffect(() => {
    useApp.getState().setEyedropper(null); // one eyedropper at a time
    // the keys stay in the window: nothing behind it hears one, and focus dropped inside comes back to it
    const win = scrim.current!.querySelector<HTMLElement>("[role=dialog]")!;
    const opener = document.activeElement as HTMLElement | null;
    win.focus({ preventScroll: true });
    const back = (e: FocusEvent) => {
      if (win.contains(e.relatedTarget as Node | null)) return;
      queueMicrotask(() => {
        if (win.isConnected && !win.contains(document.activeElement)) win.focus({ preventScroll: true });
      });
    };
    const key = (e: KeyboardEvent) => {
      const take = () => {
        e.preventDefault();
        e.stopImmediatePropagation();
      };
      if (dragging.current) {
        if (e.key === "Escape") dropper.cancelDrag.current();
        if (!["Shift", "Control", "Alt", "Meta"].includes(e.key)) take();
        return;
      }
      const at = e.target as HTMLElement;
      if (at.tagName === "INPUT" && !at.classList.contains("cp-hex")) return; // a number being typed has its own Enter and Esc
      if (e.key === "Escape") {
        take();
        latest.current.cancel();
      } else if (e.key === "Enter" && at.tagName !== "BUTTON") {
        take(); // (on a button reached with Tab, Enter presses the button)
        latest.current.apply();
      }
    };
    const hold = (e: Event) => e.stopPropagation();
    const clip = (e: Event) => {
      if (!(e.target instanceof HTMLInputElement)) e.stopPropagation();
    };
    win.addEventListener("focusout", back);
    window.addEventListener("keydown", key, true);
    document.addEventListener("keydown", hold);
    for (const type of ["copy", "cut", "paste"]) document.addEventListener(type, clip);
    return () => {
      screen.current?.abort();
      win.removeEventListener("focusout", back);
      window.removeEventListener("keydown", key, true);
      document.removeEventListener("keydown", hold);
      for (const type of ["copy", "cut", "paste"]) document.removeEventListener(type, clip);
      if (opener?.isConnected && opener !== document.body) opener.focus({ preventScroll: true });
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const step = (e: React.KeyboardEvent, keys: Record<string, () => void>) => {
    const f = keys[e.key];
    if (!f) return;
    e.preventDefault();
    e.stopPropagation();
    f();
  };
  const d = (e: React.KeyboardEvent) => (e.shiftKey ? 0.1 : 0.01);
  return (
    <CompactMeters.Provider value={false}>
      <Shell title={title} name="paint-colour" onCancel={cancel} onUse={apply} compact ownKeys scrim={scrim} picking={dropper.armed}>
        <div
          className="cp-sv"
          role="slider"
          tabIndex={0}
          aria-label="Saturation and value"
          aria-valuetext={`S ${Math.round(s * 100)}%, V ${Math.round(v * 100)}%`}
          style={{ background: svSquareCss(h) }}
          {...dragArea((box, x, y) => put(h, ...svAt(box, x, y)))}
          onKeyDown={(e) =>
            step(e, {
              ArrowLeft: () => put(h, Math.max(0, s - d(e)), v),
              ArrowRight: () => put(h, Math.min(1, s + d(e)), v),
              ArrowDown: () => put(h, s, Math.max(0, v - d(e))),
              ArrowUp: () => put(h, s, Math.min(1, v + d(e))),
            })
          }
          {...helpAttrs("Saturation and value", "Across: saturation. Up: value.", "Drag · Arrows step, `Shift` for larger steps")}
        >
          <i className="cp-sv-mark" style={{ left: `${s * 100}%`, top: `${(1 - v) * 100}%`, background: value }} />
        </div>
        <div
          className="cp-hue"
          role="slider"
          tabIndex={0}
          aria-label="Hue"
          aria-valuemin={0}
          aria-valuemax={360}
          aria-valuenow={Math.round(h)}
          style={{ background: hueStripCss() }}
          {...dragArea((box, x) => put(hueAt(box, x), s, v))}
          onKeyDown={(e) =>
            step(e, {
              ArrowLeft: () => put(Math.max(0, h - (e.shiftKey ? 10 : 1)), s, v),
              ArrowRight: () => put(Math.min(360, h + (e.shiftKey ? 10 : 1)), s, v),
            })
          }
          {...helpAttrs("Hue", "The colour's hue, 0° to 360°.", "Drag · Arrows step, `Shift` for larger steps")}
        >
          <i className="cp-hue-mark" style={{ left: `${(h / 360) * 100}%`, background: hsvToHex(h, 1, 1) }} />
        </div>
        <div className="cp-row">
          <span className="cp-pair">
            <span className="cp-new" style={{ background: value }} {...helpAttrs("New", "The colour as it is now.")} />
            <button type="button" className="cp-old" aria-label="Original" style={{ background: original.current }} onClick={() => set(original.current)} {...helpAttrs("Original", "The colour when this window opened.", "Click restores it")} />
          </span>
          <button type="button" className="icon-button" aria-label="Eyedropper" aria-pressed={dropper.armed} data-active={dropper.armed || undefined} onClick={pickOnScreen} {...helpAttrs("Eyedropper", "Takes a colour from the canvas, the app, or elsewhere on the screen.", "Click, then pick · Hold `Alt` and drag to pick live · `Esc` cancels")}>
            <Icon name="eyedropper" />
          </button>
          <HexField value={value} onChange={set} commit={commitHex} />
        </div>
        <RecentColours value={value} onPick={set} always />
        <Section title="HSV" folded>
          <Slider label="Hue" value={h} min={0} max={360} digits={0} suffix="°" onChange={(x) => put(x, s, v)} />
          <Slider label="Saturation" value={s} min={0} max={1} displayScale={100} digits={0} suffix="%" onChange={(x) => put(h, x, v)} />
          <Slider label="Value" value={v} min={0} max={1} displayScale={100} digits={0} suffix="%" onChange={(x) => put(h, s, x)} />
        </Section>
      </Shell>
    </CompactMeters.Provider>
  );
}

const hush = (e: React.SyntheticEvent) => e.stopPropagation();

/** A swatch that opens the picker on its colour. The whole visit, however long the drags, goes under
 * one gesture: one undo step, or none when cancelled. Right-click resets to `resetTo`. A colour with
 * an alpha ("#rrggbbaa") stays that see-through. Give it a `key` naming what it sets, so that it closes with it. */
export function ColourButton({ name, help, value, resetTo, onChange, className = "swatch", live }: { name: string; help: string; value: string; resetTo?: string; onChange: (value: string, gesture: string) => void; className?: string; live?: boolean }) {
  const [open, setOpen] = useState(false);
  const gesture = useRef("");
  return (
    <>
      <button
        type="button"
        className={className}
        style={{ background: value.slice(0, 7) }}
        aria-label={name}
        aria-haspopup="dialog"
        {...helpAttrs(name, help, resetTo === undefined ? "Click opens the colour window" : "Click opens the colour window · Right-click resets")}
        onClick={() => {
          gesture.current = newGestureId();
          setOpen(true);
        }}
        onContextMenu={(e) => {
          if (resetTo === undefined) return;
          e.preventDefault();
          e.stopPropagation();
          if (value !== resetTo) onChange(resetTo, newGestureId());
        }}
      />
      {open &&
        createPortal(
          // React passes a portal's events on to the panel that opened it: they are the window's own
          <div style={{ display: "contents" }} onPointerDown={hush} onPointerMove={hush} onPointerUp={hush} onClick={hush} onDoubleClick={hush} onContextMenu={hush} onMouseOver={hush} onKeyDown={hush} onKeyUp={hush} onWheel={hush}>
            <ColourPicker title={name} value={value.slice(0, 7)} onChange={(hex) => onChange(hex + value.slice(7), gesture.current)} onClose={() => setOpen(false)} live={live} />
          </div>,
          document.body,
        )}
    </>
  );
}
