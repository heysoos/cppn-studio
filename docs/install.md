# Install notes

The short version is in the README: install [uv](https://docs.astral.sh/uv/getting-started/installation/),
then `uv tool install cppn-studio --torch-backend auto`.

## Installing uv

- Windows (PowerShell): `winget install astral-sh.uv`, then open a new PowerShell window.
- macOS and Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`, then open a new terminal.

## GPUs

`--torch-backend auto` picks the PyTorch build for the NVIDIA driver it finds, or the CPU build
without one. CPPN Studio runs on the CPU too, only slower to train. Tested on Windows and
Ubuntu 22.04 with an NVIDIA GPU; Macs run on the CPU for now.

- Linux with an NVIDIA card: install the proprietary driver first (`sudo ubuntu-drivers install`).
- Changed graphics card or driver: `uv tool install cppn-studio --torch-backend auto --reinstall`.
- Plain pip works too (`pip install cppn-studio`), but on Windows pip gets the CPU-only PyTorch.

## Linux

`cppn-studio app --browser` opens the app in your web browser. The app's own window needs extra
system packages (GTK and WebKit, see [pywebview](https://pywebview.flowrl.com/guide/installation.html#linux)).

## Windows

The first time the app opens its window, it puts CPPN Studio on the Desktop and in the Start
menu, once: a shortcut you delete stays deleted. `cppn-studio shortcut` makes them again
(`--desktop` or `--start-menu` for one of them). Once the app has been started from the shortcut, double-clicking a
`.cppn` file opens it.

## From source

For working on the app. This also needs [Node.js](https://nodejs.org) to build the interface.

```bash
git clone https://github.com/heysoos/cppn-studio.git
cd cppn-studio
uv sync --extra dev
cd frontend
npm install
npm run build
cd ..
uv run cppn-studio app
```

Tests:

```bash
uv run pytest
cd frontend
npx vitest run
npm run check:theme
```

The design is described in [dev/superpowers/specs](../dev/superpowers/specs/2026-12-13-cppn-maker-design.md).

## Removing it

`uv tool uninstall cppn-studio`. Your settings, presets and recovery copies are in `~/.cppn-studio`
(`~/.cppn-maker` if you used the app when it was called CPPN Maker).
