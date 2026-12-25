// A scrolling panel body. While the mouse is inside:
// - the help bar (HelpBar, under the canvas) shows the help of the nearest element with
//   data-help (see help.ts);
// - every element whose data-link matches the hovered one gets data-lit, so a diagram and the
//   settings below it light up together. Style [data-lit] in CSS; nothing else is needed.
//   data-link-also names partners to light as well (a layer's activation lights its layer), both
//   ways: hovering an element linked "k" also lights elements that name "k" in data-link-also.
//   Links join a drawing to its setting elsewhere: never give siblings in one section the same
//   link, or hovering any of them lights them all (the layout audit flags it).
import { useEffect, useRef, type ReactNode } from "react";
import { HELP_DEFAULT, pointedHelp, useHelp, type Help } from "./help";
import { KeyText } from "./keyText";

export function HoverScope({ children, bodyClass = "" }: { children: ReactNode; bodyClass?: string }) {
  const root = useRef<HTMLDivElement>(null);
  const lit = useRef<string | null>(null);
  const show = useHelp((s) => s.show);
  useEffect(() => () => show(null), [show]); // a panel that goes away while pointed at

  const light = (el: Element | null) => {
    const r = root.current;
    const keys = el ? [el.getAttribute("data-link")!, ...(el.getAttribute("data-link-also")?.split(" ") ?? [])] : [];
    const id = keys.join(" ") || null;
    if (!r || id === lit.current) return;
    r.querySelectorAll("[data-lit]").forEach((e) => e.removeAttribute("data-lit"));
    lit.current = id;
    for (const k of keys) r.querySelectorAll(`[data-link="${CSS.escape(k)}"], [data-link-also~="${CSS.escape(k)}"]`).forEach((e) => e.setAttribute("data-lit", ""));
  };

  return (
    <div
      className="hover-scope"
      ref={root}
      onMouseOver={(e) => {
        const t = e.target as Element;
        show(pointedHelp(t));
        light(t.closest("[data-link]"));
      }}
      onMouseLeave={() => {
        show(null);
        light(null);
      }}
    >
      <div className={`hover-body ${bodyClass}`}>{children}</div>
    </div>
  );
}

/** Two lines of help and a line of keys (keys written `Ctrl+T` show as key caps): what is pointed at in a HoverScope; when nothing is,
 * `idle` (what is going on, such as a transform), or how to get help. Always the same height, so nothing moves as help comes and goes. */
export function HelpBar({ idle = null }: { idle?: Help }) {
  const help = useHelp((s) => s.help);
  return <HelpLines help={help ?? idle} />;
}

/** The help bar's lines for this help. */
export function HelpLines({ help }: { help: Help }) {
  return (
    <div className="help-bar" aria-live="polite">
      <p className="help-text">
        {help ? (
          <>
            {help.name && <b>{help.name}. </b>}
            <KeyText text={help.text} />
          </>
        ) : (
          HELP_DEFAULT
        )}
      </p>
      {help?.keys && (
        <p className="help-keys">
          <KeyText text={help.keys} />
        </p>
      )}
    </div>
  );
}
