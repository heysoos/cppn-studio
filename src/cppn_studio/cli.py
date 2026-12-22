"""Command line: create a random project, inspect one, export it, and benchmark the GPU.

    cppn-studio new PATH --width W --height H [--dpi 300] [--layers 1] [--seed 0] [--preset default]
    cppn-studio info PATH
    cppn-studio export PATH OUT [--width W] [--height H] [--print WxH] [--dpi D] [--format tiff16|png8|bigtiff16]
                               [--supersample 1|2|4] [--alpha] [--tile 1024] [--layers-dir DIR]
    cppn-studio bench [--save]
    cppn-studio app [PATH] [--browser] [--no-window] [--port N] [--idle-exit S] [--max-minutes M]
    cppn-studio mcp [PATH]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

# PyTorch and the engine load inside each command, so `cppn-studio app` can open its launch screen
# before they do.
from . import __version__
from .document.model import CPPNLayer
from .export.options import FORMATS, SUPERSAMPLES, ExportOptions, size_from_print
from .home import app_home
from .net.presets import PRESETS


def _user_errors() -> tuple[type[Exception], ...]:
    from .document.serialize import DocumentError
    from .project.file import ProjectError

    return (ProjectError, DocumentError, ValueError, FileNotFoundError)


def _cmd_new(args) -> None:
    from .assets.store import AssetStore
    from .composite.compositor import thumbnail
    from .device import get_device
    from .document.serialize import validate
    from .factory import random_document
    from .net.cppn import NetRegistry
    from .project.file import save_project
    from .render.layer import RenderContext

    doc = random_document(args.width, args.height, args.layers, args.seed, dpi=args.dpi, preset=args.preset)
    validate(doc)
    device = get_device()
    with tempfile.TemporaryDirectory() as work:
        ctx = RenderContext(device, AssetStore(Path(work)), NetRegistry(device))
        save_project(Path(args.path), doc, ctx.nets, ctx.assets, thumb=thumbnail(doc, ctx))
    print(f"created {args.path}: {args.width} x {args.height} px, {args.layers} layer(s), seed {args.seed}")


def _cmd_info(args) -> None:
    from .device import get_device
    from .project.file import load_project

    with tempfile.TemporaryDirectory() as work:
        doc, _, _ = load_project(Path(args.path), get_device(), Path(work))
    c = doc.canvas
    print(f"canvas  {c.width_px} x {c.height_px} px at {c.dpi:g} dpi  ({c.width_px / c.dpi:.2f} x {c.height_px / c.dpi:.2f} in)")
    print(f"layers  {len(doc.layers)} (bottom first)")
    for order, layer in enumerate(doc.layers):
        detail = "" if layer.kind == "group" else f"widths {layer.net.widths}" if isinstance(layer, CPPNLayer) else layer.fill if layer.kind == "fill" else f"text {layer.text[:40]!r}" if layer.kind == "text" else f"image {layer.asset}"
        hidden = "" if layer.visible else "  [hidden]"
        print(f"  {order:2d}  {layer.name:<20} {layer.kind:<6} {layer.blend:<11} {layer.opacity:4.0%}  {detail}{hidden}")


def _export_size(args, canvas) -> tuple[int, int, float]:
    dpi = args.dpi if args.dpi is not None else canvas.dpi
    aspect = canvas.width_px / canvas.height_px
    if args.print_size is not None:
        try:
            w_in, h_in = (float(v) for v in args.print_size.lower().split("x"))
        except ValueError:
            raise ValueError(f"--print must look like WIDTHxHEIGHT in inches, e.g. 24x36; got {args.print_size!r}") from None
        return (*size_from_print(w_in, h_in, dpi), dpi)
    if args.width is not None and args.height is not None:
        return args.width, args.height, dpi
    if args.width is not None:
        return args.width, round(args.width / aspect), dpi
    if args.height is not None:
        return round(args.height * aspect), args.height, dpi
    return canvas.width_px, canvas.height_px, dpi


def _cmd_export(args) -> None:
    from .device import get_device
    from .export.export import export_document, export_layers
    from .project.file import load_project
    from .render.layer import RenderContext, of_doc

    device = get_device()
    with tempfile.TemporaryDirectory() as work:
        doc, nets, assets = load_project(Path(args.path), device, Path(work))
        ctx = of_doc(RenderContext(device, assets, nets), doc)
        width, height, dpi = _export_size(args, doc.canvas)
        opts = ExportOptions(width, height, dpi, args.format, args.supersample, args.alpha, args.tile)

        def progress(done: int, total: int) -> None:
            print(f"\r  tile {done}/{total}", end="", flush=True)

        start = time.perf_counter()
        print(f"exporting {width} x {height} px at {dpi:g} dpi -> {args.out}")
        export_document(doc, ctx, Path(args.out), opts, progress=progress)
        print()
        if args.layers_dir is not None:
            print(f"exporting layers -> {args.layers_dir}")
            files = export_layers(doc, ctx, Path(args.layers_dir), opts, progress=progress)
            print(f"\n  {len(files)} layer file(s) and manifest.json")
        print(f"done in {time.perf_counter() - start:.1f} s")


def _cmd_bench(args) -> None:
    import torch

    from .device import get_device
    from .render.bench import bench_table, mads_per_sec_from, save_calibration

    device = get_device()
    print(f"device  {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    table = bench_table(device)
    for name, rate in table.items():
        print(f"  {name:<8} {rate / 1e6:8.2f} million pixels per second")
    if args.save:
        mads = mads_per_sec_from(table)
        save_calibration(app_home(), mads)
        print(f"saved calibration ({mads:.3g} multiply-adds per second) to {app_home() / 'bench.json'}")


def _cmd_app(args) -> None:
    from .app import main as app_main

    app_main.run(
        browser=args.browser,
        window=not args.no_window,
        port=args.port,
        project=args.project,
        idle_exit=args.idle_exit,
        max_minutes=args.max_minutes,
    )


def _cmd_mcp(args) -> None:
    from .mcp.server import serve

    serve(args.project, None if args.idle_stop == 0 else args.idle_stop)


def _cmd_shortcut(args) -> None:
    from .app.shortcut import command

    for link in command(args.desktop, args.start_menu):
        print(f"made {link}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cppn-studio", description="Layered CPPN art from the command line.")
    parser.add_argument("--version", action="version", version=f"cppn-studio {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    new = sub.add_parser("new", help="create a project of random CPPN layers")
    new.add_argument("path")
    new.add_argument("--width", type=int, required=True)
    new.add_argument("--height", type=int, required=True)
    new.add_argument("--dpi", type=float, default=300.0)
    new.add_argument("--layers", type=int, default=1)
    new.add_argument("--seed", type=int, default=0)
    new.add_argument("--preset", default="default", help=f"one of: {', '.join(PRESETS)}")
    new.set_defaults(func=_cmd_new)

    info = sub.add_parser("info", help="describe a project")
    info.add_argument("path")
    info.set_defaults(func=_cmd_info)

    export = sub.add_parser("export", help="export a project as an image")
    export.add_argument("path")
    export.add_argument("out")
    export.add_argument("--width", type=int)
    export.add_argument("--height", type=int)
    export.add_argument("--print", dest="print_size", metavar="WxH", help="print size in inches, e.g. 24x36")
    export.add_argument("--dpi", type=float)
    export.add_argument("--format", choices=FORMATS, default="tiff16")
    export.add_argument("--supersample", type=int, choices=SUPERSAMPLES, default=1)
    export.add_argument("--alpha", action="store_true", help="keep transparency instead of flattening")
    export.add_argument("--tile", type=int, default=1024)
    export.add_argument("--layers-dir", help="also export each layer as its own file into this folder")
    export.set_defaults(func=_cmd_export)

    app = sub.add_parser("app", help="open the CPPN Studio window")
    app.add_argument("project", nargs="?", help="a .cppn project to open")
    app.add_argument("--browser", action="store_true", help="use the default web browser instead of a window")
    app.add_argument("--no-window", action="store_true", help="only start the engine and print its address")
    app.add_argument("--port", type=int, help="port to serve on (default: any free port)")
    app.add_argument("--idle-exit", type=float, metavar="SECONDS", help="without a window: stop after this long with no client")
    app.add_argument("--max-minutes", type=float, help="without a window: stop this long after starting")
    app.set_defaults(func=_cmd_app)

    mcp = sub.add_parser("mcp", help="serve the engine to an MCP client such as Claude, over stdio")
    mcp.add_argument("project", nargs="?", help="a .cppn project to open")
    mcp.add_argument("--idle-stop", type=float, default=600.0, metavar="SECONDS", help="stop the engine after this long without a tool call, keeping the document (0: never; default 600)")
    mcp.set_defaults(func=_cmd_mcp)

    shortcut = sub.add_parser("shortcut", help="add CPPN Studio to the Desktop and Start menu (Windows)")
    shortcut.add_argument("--desktop", action="store_true", help="only on the Desktop")
    shortcut.add_argument("--start-menu", action="store_true", help="only in the Start menu")
    shortcut.set_defaults(func=_cmd_shortcut)

    bench = sub.add_parser("bench", help="measure render speed on this machine")
    bench.add_argument("--save", action="store_true", help="store the result for the app to use")
    bench.set_defaults(func=_cmd_bench)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        args.func(args)
    except _user_errors() as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
