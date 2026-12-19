# Publishing CPPN Maker on PyPI: to-do

Goal: anyone installs with `uv tool install cppn-maker --torch-backend auto` and runs
`cppn-maker app`; updates are `uv tool upgrade cppn-maker`. A double-click installer may come
later, built on top of this.

## Decisions (yours)

- [x] **License**: wanted (2026-12-19): free to use, change and share; anything made with it, art
      included, may be sold; nobody may sell the software or software made by changing it.
      Chosen: MIT + Commons Clause, plus a line that what you make is yours to sell (LICENSE added).
- [x] **Internal docs**: move `docs/superpowers/`, `docs/handoff.md`, `docs/ui-mockup-parity.md`
      to `dev/` (decided 2026-12-19); update CLAUDE.md and the README spec link to match.
- [ ] **Name**: maybe not "CPPN Maker" (e.g. "CPPN Shop"). Settle before the first upload: a
      PyPI name is for good. Renaming touches the package, command, repo, README and docs.
- [ ] **PyPI account**: create one at pypi.org and add this repo as a trusted publisher
      (workflow `release.yml`, environment `pypi`). Only you can do this.

## Package

- [x] Check the name `cppn-maker` is free on PyPI.
- [x] Add `LICENSE`.
- [x] Point `pyproject.toml` at it (`license-files = ["LICENSE"]`; not an SPDX licence, so no classifier).
- [x] Metadata: authors, `readme`, project URLs (source, issues, changelog), keywords, classifiers.
- [x] Loosen `torch==2.8.0` to a range (`>=2.8,<3`); `uv.lock` keeps exact versions for development.
- [x] Ship the built UI: hatch `artifacts` for `src/cppn_maker/app/static`, and a test or build
      check that refuses a package without `index.html`.
- [x] Confirm the icon, splash, presets JSON and effect files (`.glsl`, `.svg`) land in the wheel.
- [x] `cppn-maker shortcut` command to replace `scripts/make-shortcut.ps1` (the script is not in
      the package).

## Release workflow

- [x] On a tag: build the UI, build the wheel and sdist, install the wheel in a clean environment,
      smoke test (`cppn-maker --version`, the UI files present), publish to PyPI via trusted
      publishing.
- [x] Keep creating the GitHub release with the CHANGELOG notes; drop the zip (or keep it one
      release as a fallback).
- [ ] Try it first on TestPyPI.

## CI

- [x] A workflow on every push and PR: pytest on the CPU, vitest, `check:theme`, `npm run build`.

## README and docs

- [x] Install section: install uv, then the one command; first run `cppn-maker app`.
- [x] Absolute image URLs (PyPI renders the README, relative paths break there).
- [x] Move GPU notes, Linux window packages and building from source to `docs/install.md`.
- [x] `docs/releasing.md`: version in fewer places, "check PyPI has the version" instead of the zip;
      drop the README-version test.

## Check

- [ ] Fresh install on Windows with an NVIDIA card gets CUDA PyTorch (`--torch-backend auto`).
- [ ] Fresh install on Linux and, if possible, macOS (CPU).
- [ ] `uv tool upgrade cppn-maker` moves to the next version.
