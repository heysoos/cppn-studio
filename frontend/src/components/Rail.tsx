// The section rail: a column of picture buttons beside the tab, one section shown at a time.
// What is pinned stays above whichever section is chosen. A section can act when it is chosen
// (`onEnter`: the Weights section opens the weights drawer).
import type { KeyboardEvent, ReactNode } from "react";
import { helpAttrs } from "../kit/help";
import { type RailTab, stepRail, useRail } from "../kit/rail";

export type RailItem = { name: string; label?: string; icon: ReactNode; content: ReactNode; help?: string; onEnter?: () => void };

/** Show section `next`; a section that was not already showing is told it was entered. */
export function chooseSection(items: Pick<RailItem, "name" | "onEnter">[], current: string, next: string, choose: (name: string) => void): void {
  choose(next);
  if (next !== current) items.find((it) => it.name === next)?.onEnter?.();
}

export function Rail({ tab, items, first, pinned }: { tab: RailTab; items: RailItem[]; first: string; pinned?: ReactNode }) {
  const names = items.map((it) => it.name);
  const [chosen, choose] = useRail(tab, names, first);
  const current = items.find((it) => it.name === chosen) ?? items[0];
  const go = (name: string) => chooseSection(items, current.name, name, choose);
  const onKey = (e: KeyboardEvent<HTMLElement>) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const next = stepRail(names, current.name, e.key === "ArrowDown" ? 1 : -1);
    go(next);
    (e.currentTarget.querySelector(`[data-rail="${CSS.escape(next)}"]`) as HTMLElement | null)?.focus();
  };
  return (
    <div className="rail-tab">
      <nav className="rail" role="tablist" aria-orientation="vertical" aria-label="Sections" onKeyDown={onKey}>
        {items.map((it) => {
          const on = it.name === current.name;
          return (
            <button key={it.name} type="button" role="tab" className="rail-item" data-rail={it.name} aria-selected={on} tabIndex={on ? 0 : -1} {...helpAttrs(it.name, it.help ?? "Shows this section.", "`Up` and `Down` move along the rail")} onClick={() => go(it.name)}>
              <span className="rail-pic">{it.icon}</span>
              <span className="rail-name">{it.label ?? it.name}</span>
            </button>
          );
        })}
      </nav>
      <div className="rail-body" role="tabpanel" aria-label={current.name}>
        {pinned}
        {current.content}
      </div>
    </div>
  );
}
