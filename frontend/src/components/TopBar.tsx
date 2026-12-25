// Project name, File and View menus (the theme is under View), undo/redo and export.
import { GRID_CHOICES } from "../canvasBox/CanvasBoxBar";
import { gridMode, setGrid, useCanvasBox } from "../canvasBox/state";
import { useEffect, useRef, useState } from "react";
import { helpAttrs } from "../kit/help";
import { afterTransform, transformCanvas, newProject, openExport, openProject, openRecent, redo, saveProject, saveProjectAs, undo, useUi } from "../actions";
import { useApp } from "../state/store";
import { applyTheme, THEMES } from "../themes";
import { IconButton } from "./controls";
import { HistoryMenu } from "./History";
import { RedoIcon, UndoIcon } from "./icons";

/** A menu item; one with `items` opens a submenu beside it, and `pic` is a picture shown before the label. */
type Item = { label: string; keys?: string; checked?: boolean; run?: () => void; items?: Item[]; pic?: string; title?: string; disabled?: boolean };

function Entries({ items, close }: { items: Item[]; close: () => void }) {
  return (
    <>
      {items.map((item) => (
        <li key={item.title ?? item.label} role="none" className={item.items ? "menu-sub" : undefined}>
          <button
            type="button"
            role={item.checked === undefined ? "menuitem" : "menuitemradio"}
            aria-checked={item.checked}
            aria-haspopup={item.items ? "menu" : undefined}
            disabled={item.disabled}
            title={item.title}
            className={item.pic !== undefined ? "menu-pic-item" : undefined}
            onClick={() => {
              if (!item.run) return;
              close();
              item.run();
            }}
          >
            <span>
              {item.checked !== undefined && <i className="menu-check">{item.checked ? "✓" : ""}</i>}
              {item.pic !== undefined && <img className="menu-pic" src={item.pic} alt="" />}
              {item.label}
            </span>
            {item.keys && <kbd>{item.keys}</kbd>}
            {item.items && <span className="menu-more">›</span>}
          </button>
          {item.items && (
            <ul className="menu-list menu-flyout" role="menu">
              <Entries items={item.items} close={close} />
            </ul>
          )}
        </li>
      ))}
    </>
  );
}

function Menu({ label, items, help }: { label: string; items: Item[]; help: string }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: Event) => {
      if (e instanceof KeyboardEvent ? e.key === "Escape" : !ref.current?.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("pointerdown", close);
    window.addEventListener("keydown", close);
    return () => {
      window.removeEventListener("pointerdown", close);
      window.removeEventListener("keydown", close);
    };
  }, [open]);
  return (
    <div className="menu" ref={ref}>
      <button type="button" className="menu-button" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen((o) => !o)} {...helpAttrs(label, help, "Click opens · `Esc` closes")}>
        {label}
      </button>
      {open && (
        <ul
          className="menu-list"
          role="menu"
          ref={(list) => {
            // a menu near the right edge slides left far enough to show all of it
            if (!list) return;
            list.style.left = "0px";
            const over = list.getBoundingClientRect().right - (window.innerWidth - 6);
            if (over > 0) list.style.left = `${-over}px`;
          }}
        >
          <Entries items={items} close={() => setOpen(false)} />
        </ul>
      )}
    </div>
  );
}

export function TopBar() {
  const project = useApp((s) => s.project);
  const undoInfo = useApp((s) => s.undo);
  const theme = useApp((s) => s.theme);
  const setTheme = useApp((s) => s.setTheme);
  const requestFit = useApp((s) => s.requestFit);
  const grid = useCanvasBox(gridMode);
  const openDialog = useUi((s) => s.open);
  const recent = useApp((s) => s.recent);

  return (
    <header className="topbar">
      <span className="brand">CPPN Studio</span>
      <Menu
        label="File"
        help="New, open, save and export the project; canvas size."
        items={[
          { label: "New…", keys: "Ctrl+N", run: () => void newProject() },
          { label: "Open…", keys: "Ctrl+O", run: () => void openProject() },
          {
            label: "Open recent",
            disabled: recent.length === 0,
            items: recent.map((r) => ({ label: r.name, title: r.path, pic: r.thumb, run: () => void openRecent(r.path) })),
          },
          { label: "Save", keys: "Ctrl+S", run: () => void saveProject() },
          { label: "Save as…", keys: "Ctrl+Shift+S", run: () => void saveProjectAs() },
          { label: "Transform canvas", keys: "Ctrl+Alt+C", run: transformCanvas },
          { label: "Canvas size…", keys: "", run: () => afterTransform(() => openDialog("canvas")) },
          { label: "Export…", keys: "Ctrl+Alt+Shift+S", run: openExport },
        ]}
      />
      <Menu
        label="View"
        help="Fit the canvas to the window; the grid; the colour theme."
        items={[
          { label: "Fit to window", keys: "Ctrl+0", run: requestFit },
          { label: "Grid", keys: "Shift+G", items: GRID_CHOICES.map((g) => ({ label: g.label, checked: grid === g.value, run: () => setGrid(g.value) })) },
          ...THEMES.map((t) => ({
            label: `${t.label} theme`,
            checked: theme === t.id,
            run: () => {
              applyTheme(t.id);
              setTheme(t.id);
            },
          })),
        ]}
      />
      <div className="topbar-group">
        <IconButton title={undoInfo.undoLabel ? `Undo ${undoInfo.undoLabel}` : "Undo"} help="Undoes the last edit." keys="`Ctrl+Z`" disabled={!undoInfo.canUndo} onClick={undo}>
          <UndoIcon />
        </IconButton>
        <IconButton title={undoInfo.redoLabel ? `Redo ${undoInfo.redoLabel}` : "Redo"} help="Redoes the last undone edit." keys="`Ctrl+Y`" disabled={!undoInfo.canRedo} onClick={redo}>
          <RedoIcon />
        </IconButton>
      </div>
      <HistoryMenu />
      <span className="project" title={project.path ?? "Not saved yet"}>
        {project.name}
        {project.dirty && <span className="dirty" title="Unsaved changes" aria-label="Unsaved changes" />}
      </span>
      <button type="button" className="button button-primary" onClick={openExport} {...helpAttrs("Export", "Renders the picture at full size to a file.", "`Ctrl+Alt+Shift+S`")}>
        Export
      </button>
    </header>
  );
}
