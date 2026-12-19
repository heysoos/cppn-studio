<p align="center"><img src="docs/images/logo.png" width="96" alt=""></p>
<h1 align="center">CPPN Maker</h1>
<p align="center">Layered generative art from small neural networks, at any resolution.</p>

![The CPPN Maker window](docs/images/app.png)

A CPPN is a small network that turns a position into a colour, so its picture has no fixed size:
the same layer renders as a thumbnail or a 36-inch print. CPPN Maker stacks these networks as
layers with blend modes, masks and paint, trains them toward images, and exports 16-bit TIFF.

## Install

The app is set up by [uv](https://docs.astral.sh/uv/), which also fetches Python 3.12 and
PyTorch. On Windows and Linux that is the NVIDIA build, which falls back to the CPU without an
NVIDIA card. Tested on Windows and Ubuntu 22.04 with an NVIDIA GPU; macOS is not tested yet.

### Windows

In PowerShell:

```powershell
winget install astral-sh.uv
# open a new PowerShell window so uv is found, then:
curl.exe -LO https://github.com/heysoos/cppn-maker/releases/download/v0.2.2/cppn-maker-0.2.2.zip
Expand-Archive cppn-maker-0.2.2.zip .
cd cppn-maker-0.2.2
uv sync
uv run cppn-maker app
```

### macOS

In Terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
curl -LO https://github.com/heysoos/cppn-maker/releases/download/v0.2.2/cppn-maker-0.2.2.zip
unzip cppn-maker-0.2.2.zip
cd cppn-maker-0.2.2
uv sync
uv run cppn-maker app
```

Macs run on the CPU for now.

### Linux (Ubuntu)

```bash
sudo apt install curl unzip
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
curl -LO https://github.com/heysoos/cppn-maker/releases/download/v0.2.2/cppn-maker-0.2.2.zip
unzip cppn-maker-0.2.2.zip
cd cppn-maker-0.2.2
uv sync
uv run cppn-maker app --browser
```

`--browser` opens the app in your web browser. The app's own window needs extra system
packages on Linux. For NVIDIA cards, install the proprietary driver (`sudo ubuntu-drivers install`).

### From source

For working on the app. This also needs [Node.js](https://nodejs.org) to build the interface.

```bash
git clone https://github.com/heysoos/cppn-maker.git
cd cppn-maker
uv sync --extra dev
cd frontend
npm install
npm run build
cd ..
```

## Use

### The app

```powershell
uv run cppn-maker app                # add a .cppn path to open a project
uv run cppn-maker app --browser      # in your web browser instead of a window
```

On Windows, this makes a desktop shortcut to double-click:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\make-shortcut.ps1 -Desktop
```

Once the app has been started from the shortcut, double-clicking a `.cppn` file opens it.

- **Layers**: CPPN, image and paint layers (brush, marquee, fill with a colour or gradient) with blend modes, opacity, masks and clipping.
- **Network**: presets, seed, zoom, input formulas, layer widths and activations. Randomize, or lock what should stay.
- **Train**: pull a layer toward an image, a style, or other layers marked as target, while keeping its original look.
- **Export**: PNG or 16-bit TIFF at any size, whole or one file per layer.

Controls and shortcuts are in the [guide](docs/guide.md).

### Command line

```bash
uv run cppn-maker new out/print.cppn --width 7200 --height 10800 --layers 3 --seed 11
uv run cppn-maker info out/print.cppn
uv run cppn-maker export out/print.cppn out/print.tif --supersample 2
uv run cppn-maker export out/print.cppn out/small.png --width 1200 --format png8
```

`cppn-maker <command> --help` lists every option.

### With Claude

`cppn-maker mcp` serves the engine to Claude over the Model Context Protocol: it can open a
project, try variations, train, look at the results and save candidates. See the
[MCP guide](docs/mcp.md).

## Presets

![The built-in presets](docs/images/presets.jpg)

Twenty-one networks from the web version, plus shape presets and any you save yourself.

## Development

```bash
uv run pytest
cd frontend
npm test
npm run check:theme
```

The design is described in [docs/superpowers/specs](docs/superpowers/specs/2026-12-13-cppn-maker-design.md).

## License

Free to use, change and share, and what you make with it is yours to sell. Selling the app
itself, or software built from it, is not allowed. MIT with the Commons Clause: see [LICENSE](LICENSE).
