// The palette window: opened from the Output section's palette bar. Tabs are the ways of making
// stops (presets, a harmony wheel, cosine waves, colours picked off a picture); the right column is
// this layer's real picture, the bar and the stops themselves. Every edit goes to the layer at once
// as one undo step; Cancel puts the palette back.
import { useEffect, useMemo, useRef, useState } from "react";
import { Pic, useLayerPicture } from "../effects/EffectsTab";
import { Button, IconButton, NumberField, Slider } from "../components/controls";
import { CloseIcon, HarmonyIcon, ImageIcon, LoopIcon, PlusIcon, RampIcon, TrashIcon, WaveIcon } from "../components/icons";
import { Choice } from "../kit/Choice";
import { helpAttrs } from "../kit/help";
import { KeyText } from "../kit/keyText";
import { useMovable } from "../kit/move";
import type { CPPNLayer, GradientStop, NetworkSpec } from "../protocol";
import { dropColour, useRecentColours } from "../state/recent";
import { newGestureId, useApp } from "../state/store";
import { lchToRgb, rgbToHex } from "./colour";
import {
  appendStops,
  COSINE_DEFAULT,
  COSINES,
  cosineFrom,
  HARMONIES,
  HARMONY_DEFAULT,
  harmonyHues,
  harmonyShown,
  harmonyStops,
  paletteCss,
  RAMPS,
  samePalette,
  usesSpread,
  type CosineSettings,
  type HarmonySettings,
  type Palette,
  type Preset,
} from "./palette";
import { imageSources, wheelHue } from "./window";

type Props = Partial<Pick<NetworkSpec, "gradient" | "gradient_loop" | "gradient_space">>;
type Tab = "Presets" | "Harmony" | "Cosine" | "From image";
const TABS: Tab[] = ["Presets", "Harmony", "Cosine", "From image"];
const TAB_ICONS: Record<Tab, () => JSX.Element> = { Presets: RampIcon, Harmony: HarmonyIcon, Cosine: WaveIcon, "From image": ImageIcon };

export const paletteOf = (net: NetworkSpec): Palette => ({ stops: net.gradient, loop: net.gradient_loop, space: net.gradient_space });

/** Stop / Loop and RGB / OKLab, each chip showing this palette that way. */
export function WrapMix({ pal, onChange }: { pal: Palette; onChange: (p: Props) => void }) {
  return (
    <div className="pal-two">
      <div className="kit-block">
        <div className="kit-label">Wrap</div>
        <Choice
          label="Wrap"
          help="Stop runs the palette once. Loop blends the last colour back to the first, so values go round like hue."
          value={pal.loop ? "loop" : "stop"}
          options={[
            { value: "stop", label: "Stop", picture: paletteCss({ ...pal, loop: false }, 12) },
            { value: "loop", label: "Loop", picture: paletteCss({ ...pal, loop: true }, 12) },
          ]}
          onPick={(v) => onChange({ gradient_loop: v === "loop" })}
          onReset={() => onChange({ gradient_loop: false })}
        />
      </div>
      <div className="kit-block">
        <div className="kit-label">Mix</div>
        <Choice
          label="Mix"
          help="How colours between stops blend. OKLab keeps the middle of a blend even and clean; RGB is the plain blend."
          value={pal.space}
          options={[
            { value: "rgb", label: "RGB", picture: paletteCss({ ...pal, space: "rgb" }, 12) },
            { value: "oklab", label: "OKLab", picture: paletteCss({ ...pal, space: "oklab" }, 12) },
          ]}
          onPick={(v) => onChange({ gradient_space: v })}
          onReset={() => onChange({ gradient_space: "rgb" })}
        />
      </div>
    </div>
  );
}

/** The palette as a bar, with a diamond under it for each stop. */
export function PaletteBar({ pal, onOpen }: { pal: Palette; onOpen?: () => void }) {
  return (
    <>
      <div
        className="pal-bar"
        data-open={onOpen ? "" : undefined}
        style={{ background: paletteCss(pal) }}
        onClick={onOpen}
        role={onOpen ? "button" : undefined}
        tabIndex={onOpen ? 0 : undefined}
        onKeyDown={(e) => onOpen && (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onOpen())}
        {...(onOpen ? helpAttrs("Palette", "The colours the output is read through. Click for presets, harmonies, cosine waves and colours from a picture.", "Click opens") : {})}
      />
      <div className="pal-marks">
        {pal.stops.map(([p, c], i) => (
          <b key={i} style={{ left: `${p * 100}%`, background: c }} />
        ))}
      </div>
    </>
  );
}

export function PaletteWindow({ layer, onClose }: { layer: CPPNLayer; onClose: () => void }) {
  const win = useMovable("palette");
  const sendCmd = useApp((s) => s.sendCmd);
  const net = layer.net;
  const pal = paletteOf(net);
  const gesture = useRef(newGestureId());
  const original = useRef<Props>({ gradient: net.gradient, gradient_loop: net.gradient_loop, gradient_space: net.gradient_space });
  const [tab, setTab] = useState<Tab>("Presets");
  const [draft, setDraft] = useState<Props>({});
  const raw = useLayerPicture(layer, "palette");

  // Drags send at most every 50 ms; the last one always goes.
  const pending = useRef<Props | null>(null);
  const timer = useRef(0);
  const flush = () => {
    timer.current = 0;
    if (pending.current) sendCmd({ op: "set_net", id: layer.id, props: pending.current }, gesture.current);
    pending.current = null;
  };
  const change = (props: Props) => {
    pending.current = { ...pending.current, ...props };
    setDraft((d) => ({ ...d, ...props }));
    if (!timer.current) timer.current = window.setTimeout(flush, 50);
  };
  useEffect(() => () => window.clearTimeout(timer.current), []);

  const cancel = () => {
    window.clearTimeout(timer.current);
    timer.current = 0;
    pending.current = null;
    sendCmd({ op: "set_net", id: layer.id, props: original.current }, gesture.current);
    onClose();
  };
  const use = () => {
    window.clearTimeout(timer.current);
    flush();
    onClose();
  };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") cancel();
      else if (e.key === "Enter" && !(e.target instanceof HTMLInputElement)) use();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }); // eslint-disable-line react-hooks/exhaustive-deps

  // A press on the scrim cancels and nothing else: the click that follows is swallowed.
  const onScrimDown = (e: React.PointerEvent) => {
    if (e.target !== e.currentTarget) return;
    e.preventDefault();
    const swallow = (c: MouseEvent) => {
      c.stopPropagation();
      c.preventDefault();
    };
    window.addEventListener("click", swallow, { capture: true, once: true });
    window.setTimeout(() => window.removeEventListener("click", swallow, true), 400);
    cancel();
  };

  // What the window shows follows what was last sent, so drags look instant.
  const shown: Palette = { stops: draft.gradient ?? pal.stops, loop: draft.gradient_loop ?? pal.loop, space: draft.gradient_space ?? pal.space };

  return (
    <div className="scrim scrim-faint" onPointerDown={onScrimDown}>
      <div className="pw" role="dialog" aria-label="Palette" aria-modal="true" ref={win.ref} style={win.style}>
        <div className="pw-head" {...win.handle}>
          Palette
          <div className="pw-tabs" role="tablist">
            {TABS.map((t) => {
              const TabIcon = TAB_ICONS[t];
              return (
                <button key={t} type="button" role="tab" aria-selected={t === tab} onClick={() => setTab(t)}>
                  <TabIcon />
                  {t}
                </button>
              );
            })}
          </div>
          <button type="button" className="pw-x" aria-label="Close" onClick={cancel} {...helpAttrs("Close", "Closes without applying.", "`Esc`")}>
            <CloseIcon />
          </button>
        </div>
        <div className="pw-body">
          <div className="pw-main">
            {tab === "Presets" && <PresetsTab pal={shown} onChange={change} />}
            {tab === "Harmony" && <HarmonyTab loop={shown.loop} stops={shown.stops} onChange={change} />}
            {tab === "Cosine" && <CosineTab onChange={change} />}
            {tab === "From image" && <ImageTab layer={layer} stops={shown.stops} onChange={change} />}
          </div>
          <div className="pw-prev">
            <div className="pw-pic">
              <Pic raw={raw} look={layer} />
            </div>
            <div className="pw-bar">
              <PaletteBar pal={shown} />
            </div>
            <WrapMix pal={shown} onChange={change} />
            <Stops stops={shown.stops} onChange={(gradient) => change({ gradient })} />
            <RecentColours />
          </div>
        </div>
        <div className="pw-foot">
          <span className="pw-keys">
            <KeyText text="`Enter`: apply · `Esc`: cancel" />
          </span>
          <Button onClick={cancel}>Cancel</Button>
          <Button kind="primary" onClick={use}>
            Apply
          </Button>
        </div>
      </div>
    </div>
  );
}

/** The colours painted with lately, newest first: click sets the colour being edited (the front one in a layer's palette), right-click forgets one. */
export function RecentColours({ which = "colour", always }: { which?: "colour" | "background"; /** show the row with none yet */ always?: boolean }) {
  const recent = useRecentColours();
  const setBrush = useApp((s) => s.setBrush);
  const front = useApp((s) => s.brush[which]);
  if (!recent.length && !always) return null;
  return (
    <div className="pw-recent" role="listbox" aria-label="Recent">
      <span className="pw-recent-head">Recent{!recent.length && <span className="pw-recent-none"> · none</span>}</span>
      {recent.map((c) => (
        <button
          key={c}
          type="button"
          role="option"
          aria-selected={c === front.toLowerCase()}
          aria-label={c}
          style={{ background: c }}
          onClick={() => setBrush({ [which]: c })}
          onContextMenu={(e) => {
            e.preventDefault();
            dropColour(c);
          }}
          {...helpAttrs(c, "A colour painted with lately.", "Click sets the colour · Right-click forgets it")}
        />
      ))}
    </div>
  );
}

export function Stops({ stops, onChange }: { stops: GradientStop[]; onChange: (s: GradientStop[]) => void }) {
  const put = (i: number, s: GradientStop) => onChange(stops.map((x, j) => (j === i ? s : x)));
  return (
    <div className="pw-stops">
      {stops.map(([pos, colour], i) => (
        <div className="row" key={i}>
          <input type="color" className="swatch" value={colour} onChange={(e) => put(i, [pos, e.target.value])} aria-label={`Colour of stop ${i + 1}`} />
          <NumberField value={pos * 100} digits={0} suffix="%" onCommit={(p) => put(i, [Math.min(1, Math.max(0, p / 100)), colour])} />
          <IconButton title="Remove this colour" disabled={stops.length <= 2} onClick={() => onChange(stops.filter((_, j) => j !== i))}>
            <TrashIcon />
          </IconButton>
        </div>
      ))}
      <Button onClick={() => onChange([...stops, [1, stops[stops.length - 1][1]]])}>
        <PlusIcon />
        Add a colour
      </Button>
    </div>
  );
}

function PresetGrid({ list, pal, onChange }: { list: Preset[]; pal: Palette; onChange: (p: Props) => void }) {
  return (
    <div className="pal-presets" role="listbox">
      {list.map((p) => (
        <button
          key={p.name}
          type="button"
          role="option"
          aria-selected={p.loop === pal.loop && samePalette(p.stops, pal.stops)}
          onClick={() => onChange({ gradient: p.stops, gradient_loop: p.loop })}
          {...helpAttrs(p.name, p.loop ? "A cosine palette: it loops, so Wrap turns to Loop." : "Loads these colours into the stops.", "Click loads")}
        >
          <i style={{ background: paletteCss({ ...pal, stops: p.stops, loop: p.loop }, 24) }} />
          <span>
            {p.name}
            {p.loop && (
              <em>
                <LoopIcon />
              </em>
            )}
          </span>
        </button>
      ))}
    </div>
  );
}

export function PresetsTab({ pal, onChange }: { pal: Palette; onChange: (p: Props) => void }) {
  return (
    <>
      <div className="kit-label">Ramps</div>
      <PresetGrid list={RAMPS} pal={pal} onChange={onChange} />
      <div className="kit-label">Cosine · loop</div>
      <PresetGrid list={COSINES} pal={pal} onChange={onChange} />
    </>
  );
}

// The window remembers each tab's settings while it is open.
let harmonyMemo: HarmonySettings = HARMONY_DEFAULT;
let cosineMemo: CosineSettings = COSINE_DEFAULT;

const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export function HarmonyTab({ loop, stops, onChange }: { loop: boolean; stops: GradientStop[]; onChange: (p: Props) => void }) {
  const [h, setH] = useState(harmonyMemo);
  const chosen = harmonyShown(h, loop, stops); // nothing shows as chosen until the palette is this harmony
  const wheel = useRef<HTMLCanvasElement>(null);
  const put = (next: Partial<HarmonySettings>) => {
    const s = { ...h, ...next };
    harmonyMemo = s;
    setH(s);
    onChange({ gradient: harmonyStops(s, loop) });
  };
  useEffect(() => drawWheel(wheel.current, h), [h]);
  const dragTo = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    put({ hue: wheelHue(e.clientX, e.clientY, r.left + r.width / 2, r.top + r.height / 2) });
  };
  return (
    <>
      <div className="kit-label">Harmony</div>
      <div className="pal-harm" role="listbox" aria-label="Harmony">
        {HARMONIES.map((m) => (
          <button key={m.key} type="button" role="option" aria-selected={chosen && m.key === h.mode} onClick={() => put({ mode: m.key })}>
            <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden>
              <circle cx="7" cy="7" r="5" fill="none" stroke="currentColor" strokeOpacity=".35" />
              {harmonyHues(m.key, 0, 35).map((a, i) => (
                <circle key={i} cx={7 + 5 * Math.cos(((a - 90) * Math.PI) / 180)} cy={7 + 5 * Math.sin(((a - 90) * Math.PI) / 180)} r="1.8" fill="currentColor" />
              ))}
            </svg>
            {m.label}
          </button>
        ))}
      </div>
      <div className="pal-wheel-wrap">
        <canvas
          ref={wheel}
          className="pal-wheel"
          width={300}
          height={300}
          onPointerDown={(e) => {
            if (e.button) return;
            e.currentTarget.setPointerCapture(e.pointerId);
            dragTo(e);
          }}
          onPointerMove={(e) => e.currentTarget.hasPointerCapture(e.pointerId) && dragTo(e)}
          onContextMenu={(e) => {
            e.preventDefault();
            put({ hue: HARMONY_DEFAULT.hue });
          }}
          {...helpAttrs("Base hue", "Drag the big dot round the wheel; the others follow the harmony. Every dot is equally bright.", "Drag · Right-click resets")}
        />
        <div className="pal-wheel-side">
          {usesSpread(h.mode) && <Slider label="Spread" value={h.spread} min={10} max={60} digits={0} suffix="°" resetTo={HARMONY_DEFAULT.spread} help="How far apart neighbouring and split colours sit." onChange={(spread) => put({ spread })} />}
          <Slider label="Colour" value={h.chroma} min={0.02} max={0.3} displayScale={100 / 0.3} digits={0} suffix="%" resetTo={HARMONY_DEFAULT.chroma} help="How vivid the colours are." onChange={(chroma) => put({ chroma })} />
          <div className="kit-label">Value ramp</div>
          <Choice
            label="Value ramp"
            help="Dark–light adds a dark start and a light finish, so the palette also runs from dark to light."
            value={h.ramp ? "on" : "off"}
            options={[
              { value: "off", label: "None" },
              { value: "on", label: "Dark–light" },
            ]}
            onPick={(v) => put({ ramp: v === "on" })}
            onReset={() => put({ ramp: HARMONY_DEFAULT.ramp })}
          />
          <Button onClick={() => put({ hue: Math.random() * 360 })}>Random hue</Button>
        </div>
      </div>
    </>
  );
}

function drawWheel(cv: HTMLCanvasElement | null, h: HarmonySettings) {
  const g = cv?.getContext("2d");
  if (!cv || !g) return;
  const S = cv.width;
  const c = S / 2;
  const R = S * 0.46;
  const r0 = S * 0.3;
  const rad = (a: number) => (a * Math.PI) / 180;
  g.clearRect(0, 0, S, S);
  for (let a = 0; a < 360; a += 2) {
    g.beginPath();
    g.arc(c, c, R, rad(a), rad(a + 2.6));
    g.arc(c, c, r0, rad(a + 2.6), rad(a), true);
    g.fillStyle = rgbToHex(lchToRgb(0.72, h.chroma, a));
    g.fill();
  }
  const ink = css("--c-ink");
  const shade = css("--c-bench");
  const rr = (R + r0) / 2;
  harmonyHues(h.mode, h.hue, h.spread).forEach((hue, i) => {
    const x = c + rr * Math.cos(rad(hue));
    const y = c + rr * Math.sin(rad(hue));
    g.beginPath();
    g.moveTo(c, c);
    g.lineTo(x, y);
    g.globalAlpha = 0.35;
    g.strokeStyle = ink;
    g.lineWidth = 2;
    g.stroke();
    g.globalAlpha = 1;
    g.beginPath();
    g.arc(x, y, i === 0 ? 15 : 10, 0, Math.PI * 2);
    g.fillStyle = rgbToHex(lchToRgb(0.72, h.chroma, hue));
    g.fill();
    g.strokeStyle = shade; // a dark halo, then a light rim: the dot stands out from the ring it sits on
    g.lineWidth = 9;
    g.stroke();
    g.strokeStyle = ink;
    g.lineWidth = 4;
    g.stroke();
  });
}

export function CosineTab({ onChange }: { onChange: (p: Props) => void }) {
  const [c, setC] = useState(cosineMemo);
  const curves = useRef<HTMLCanvasElement>(null);
  const put = (next: Partial<CosineSettings>) => {
    const s = { ...c, ...next };
    cosineMemo = s;
    setC(s);
    onChange({ gradient: cosineFrom(s), gradient_loop: true });
  };
  useEffect(() => {
    const cv = curves.current;
    const g = cv?.getContext("2d");
    if (!cv || !g) return;
    const w = (cv.width = cv.clientWidth * 2);
    const h = (cv.height = 220);
    g.clearRect(0, 0, w, h);
    ["--c-chan-r", "--c-chan-g", "--c-chan-b"].forEach((name, k) => {
      g.beginPath();
      for (let x = 0; x <= w; x += 2) {
        const v = 0.5 + c.contrast * Math.cos(2 * Math.PI * (c.repeats * (x / w) + c.shift[k]));
        const y = h - 10 - v * (h - 20);
        if (x) g.lineTo(x, y);
        else g.moveTo(x, y);
      }
      g.strokeStyle = css(name);
      g.lineWidth = 3;
      g.stroke();
    });
  }, [c]);
  const shift = (k: number) => (v: number) => put({ shift: c.shift.map((s, j) => (j === k ? v : s)) as CosineSettings["shift"] });
  return (
    <>
      <div className="kit-label">R G B waves</div>
      <canvas ref={curves} className="pal-curves" />
      {(["Red", "Green", "Blue"] as const).map((name, k) => (
        <Slider key={name} label={`${name} shift`} value={c.shift[k]} min={0} max={1} digits={2} resetTo={COSINE_DEFAULT.shift[k]} help={`Slides the ${name.toLowerCase()} wave along.`} onChange={shift(k)} />
      ))}
      <Slider label="Repeats" value={c.repeats} min={1} max={3} step={1} digits={0} resetTo={COSINE_DEFAULT.repeats} help="How many times the waves go round in one loop." onChange={(v) => put({ repeats: Math.round(v) })} />
      <Slider label="Contrast" value={c.contrast} min={0.1} max={0.5} displayScale={200} digits={0} suffix="%" resetTo={COSINE_DEFAULT.contrast} help="How far the waves swing: low is soft, high is bold." onChange={(contrast) => put({ contrast })} />
    </>
  );
}

const MAX_PICKS = 6;

function ImageTab({ layer, stops, onChange }: { layer: CPPNLayer; stops: GradientStop[]; onChange: (p: Props) => void }) {
  const doc = useApp((s) => s.doc);
  const sources = useMemo(() => (doc ? imageSources(doc, layer.id) : []), [doc, layer.id]);
  const [asset, setAsset] = useState<string | null>(sources[0]?.asset ?? null);
  const [picks, setPicks] = useState<{ x: number; y: number; hex: string }[]>([]);
  // Picks go after the palette as it was before the first one; `made` is what they last made of it.
  const base = useRef<GradientStop[]>(stops);
  const made = useRef<GradientStop[] | null>(null);
  const cv = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    setPicks([]);
    made.current = null;
    const el = cv.current;
    if (!asset || !el) return;
    const img = new Image();
    img.onload = () => {
      el.width = img.naturalWidth;
      el.height = img.naturalHeight;
      el.getContext("2d", { willReadFrequently: true })?.drawImage(img, 0, 0);
    };
    img.src = `/api/assets/${asset}/thumb?size=256`;
  }, [asset]);

  /** Whether the palette is still what the picks made: if it was changed since, picks start again from it. */
  const ours = () => !!made.current && samePalette(made.current, stops);
  const take = (next: typeof picks) => {
    setPicks(next);
    const gradient = appendStops(base.current, next.map((p) => p.hex));
    made.current = gradient;
    onChange({ gradient });
  };
  const pick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const el = e.currentTarget;
    const r = el.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width;
    const y = (e.clientY - r.top) / r.height;
    const d = el.getContext("2d")?.getImageData(Math.min(el.width - 1, Math.floor(x * el.width)), Math.min(el.height - 1, Math.floor(y * el.height)), 1, 1).data;
    if (!d) return;
    const fresh = !ours();
    if (fresh) base.current = stops;
    take([...(fresh ? [] : picks), { x, y, hex: rgbToHex([d[0] / 255, d[1] / 255, d[2] / 255]) }].slice(-MAX_PICKS));
  };
  const drop = (next: typeof picks) => (ours() ? take(next) : setPicks([]));

  if (!sources.length) return <p className="caption">No picture to pick from. Add a training target image or an image layer.</p>;
  return (
    <>
      {sources.length > 1 && (
        <Choice label="Picture" value={asset ?? ""} options={sources.map((s) => ({ value: s.asset, label: s.label, picture: `/api/assets/${s.asset}/thumb?size=64` }))} onPick={setAsset} />
      )}
      <div className="kit-label">
        {sources.find((s) => s.asset === asset)?.label ?? "Picture"} <span className="pal-note">click adds a stop</span>
      </div>
      <div className="pal-imgpick">
        <canvas
          ref={cv}
          onClick={pick}
          onContextMenu={(e) => {
            e.preventDefault();
            drop([]);
          }}
          {...helpAttrs("Pick colours", `Adds the colour under the pointer as a stop after the last; up to ${MAX_PICKS}.`, "Click adds · Right-click takes them out")}
        />
        {picks.map((p, i) => (
          <b
            key={i}
            style={{ left: `${p.x * 100}%`, top: `${p.y * 100}%`, background: p.hex }}
            onContextMenu={(e) => {
              e.preventDefault();
              drop(picks.filter((_, j) => j !== i));
            }}
          />
        ))}
      </div>
      <div className="kit-label">Picked</div>
      <div className="pal-picked">
        {picks.length ? picks.map((p, i) => <span key={i} className="swatch" style={{ background: p.hex }} />) : <span className="caption">None yet</span>}
      </div>
    </>
  );
}
