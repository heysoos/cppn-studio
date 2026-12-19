<p align="center"><img src="https://raw.githubusercontent.com/heysoos/cppn-maker/main/docs/images/logo.png" width="96" alt=""></p>
<h1 align="center">CPPN Maker</h1>
<p align="center">Layered generative art from small neural networks, at any resolution.</p>

![The CPPN Maker window](https://raw.githubusercontent.com/heysoos/cppn-maker/main/docs/images/app.png)

A CPPN is a small network that turns a position into a colour, so its picture has no fixed size:
the same layer renders as a thumbnail or a 36-inch print. CPPN Maker stacks these networks as
layers with blend modes, masks and paint, trains them toward images, and exports 16-bit TIFF.

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then in a new terminal:

```bash
uv tool install cppn-maker --torch-backend auto
cppn-maker app
```

uv fetches Python and the PyTorch that suits your computer (NVIDIA or CPU). Update with
`uv tool upgrade cppn-maker`. On Windows, `cppn-maker shortcut` adds it to the Desktop and Start
menu. GPUs, Linux and building from source: [install notes](https://github.com/heysoos/cppn-maker/blob/main/docs/install.md).

## Use

```bash
cppn-maker app                # add a .cppn path to open a project
cppn-maker app --browser      # in your web browser instead of a window
```

- **Layers**: CPPN, image, paint and text layers (brush, marquee, fill with a colour or gradient) with blend modes, opacity, masks and clipping.
- **Network**: presets, seed, zoom, input formulas, layer widths and activations. Randomize, or lock what should stay.
- **Train**: pull a layer toward an image, a style, or other layers marked as target, while keeping its original look.
- **Effects**: blur, colour, threshold, colormap, colour to alpha and more, stacked per layer.
- **Export**: PNG or 16-bit TIFF at any size, whole or one file per layer.

Controls and shortcuts are in the [guide](https://github.com/heysoos/cppn-maker/blob/main/docs/guide.md).

### Command line

```bash
cppn-maker new print.cppn --width 7200 --height 10800 --layers 3 --seed 11
cppn-maker info print.cppn
cppn-maker export print.cppn print.tif --supersample 2
cppn-maker export print.cppn small.png --width 1200 --format png8
```

`cppn-maker <command> --help` lists every option.

### With Claude

`cppn-maker mcp` serves the engine to Claude over the Model Context Protocol: it can open a
project, try variations, train, look at the results and save candidates. See the
[MCP guide](https://github.com/heysoos/cppn-maker/blob/main/docs/mcp.md).

## Presets

![The built-in presets](https://raw.githubusercontent.com/heysoos/cppn-maker/main/docs/images/presets.jpg)

Twenty-one networks from the web version, plus shape presets and any you save yourself.

## License

Free to use, change and share, and what you make with it is yours to sell. Selling the app
itself, or software built from it, is not allowed. MIT with the Commons Clause: see
[LICENSE](https://github.com/heysoos/cppn-maker/blob/main/LICENSE).
