// The last few things asked of the engine, for the entry an error leaves in logs/errors.log
// (net/errors.ts). Names only: no values, texts or paths.
const KEPT = 10;
/** What the page asks for by itself, or what says nothing about the user's steps. */
const BY_ITSELF = new Set(["render", "variations", "hello", "ui_error", "watch_grads", "step_pictures", "remember"]);

type Message = { type?: unknown; action?: unknown; cmd?: { op?: unknown; props?: unknown } };

function nameOf(message: Message): string | null {
  if (typeof message.type !== "string" || BY_ITSELF.has(message.type)) return null;
  if (message.type !== "cmd") return typeof message.action === "string" ? `${message.type} ${message.action}` : message.type;
  const props = message.cmd?.props;
  const changed = props && typeof props === "object" ? Object.keys(props).slice(0, 4).join(",") : "";
  return `${message.cmd?.op}${changed && ` ${changed}`}`;
}

export class Trail {
  private kept: { name: string; times: number }[] = [];

  note(message: object): void {
    const name = nameOf(message);
    if (!name) return;
    const last = this.kept[this.kept.length - 1];
    if (last?.name === name) last.times++; // a drag sends many
    else this.kept = [...this.kept.slice(1 - KEPT), { name, times: 1 }];
  }

  steps(): string[] {
    return this.kept.map(({ name, times }) => (times > 1 ? `${name} ×${times}` : name));
  }
}

export const trail = new Trail();
