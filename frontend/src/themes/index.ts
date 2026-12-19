// The list of themes. To add one: copy darkroom.css, rename the data-theme selector, import it here and list it.
import "./tokens.css";
import "./darkroom.css";
import "./lightbox.css";

export const THEMES = [
  { id: "darkroom", label: "Darkroom" },
  { id: "lightbox", label: "Lightbox" },
] as const;

// Named before the app became CPPN Studio; kept so saved choices carry over.
const KEY = "cppn-maker.theme";

export function savedTheme(): string {
  const saved = localStorage.getItem(KEY);
  return THEMES.some((t) => t.id === saved) ? saved! : THEMES[0].id;
}

export function applyTheme(id: string): void {
  document.documentElement.dataset.theme = id;
  localStorage.setItem(KEY, id);
}
