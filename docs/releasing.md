# Releasing

A checklist, kept short. When a release teaches something new, change a line here rather than
adding a section. `tests/test_version.py`, `test_release.py` and `test_licences.py` catch the items marked ✓.

## Version (MAJOR.MINOR.PATCH)

Minor for new features, patch for fixes only. The splash, status bar, `--version` and the MCP
server all read `__version__`; nothing else holds the number.

- [ ] `src/cppn_studio/__init__.py` `__version__` ✓
- [ ] `frontend/package.json` and `frontend/package-lock.json` (two places) ✓
- [ ] `CHANGELOG.md`: a `## X.Y.Z` section ✓ (it becomes the GitHub release notes)

## Changelog

Read `git log vPREVIOUS..HEAD`. Group by area, most interesting first, one line each; say what a
user can now do, not how. Lead with whether old projects still open.

## Docs

- [ ] `docs/mcp.md`: every command in `Session` ✓ (UI-only ones are listed in the test)
- [ ] `docs/guide.md`: each new panel or tool, a few lines
- [ ] `docs/effects.md`: new effects
- [ ] `CLAUDE.md`: new folders or rules
- [ ] README: only install steps, links and the screenshot, with absolute links (PyPI shows it) and
  no version number ✓. `scripts/readme_screenshot.py` remakes `docs/images/app.png` (build the UI
  first); look at it before committing
- [ ] `docs/install.md`: anything new about installing
- [ ] `CREDITS.md`: whose ideas are new since the last release; `THIRD_PARTY_LICENSES.txt`: new libraries in the
  UI ✓, and new fonts or code by others

## Ship

- [ ] `pytest -q`, `npx vitest run`, `npm run check:theme`, `npm run build`
- [ ] Commit, then tag `vX.Y.Z` (the release workflow refuses a tag that isn't `__version__`)
- [ ] Push `app` to `origin/app` and `origin/main`, then the tag; only when the user says so
- [ ] The release workflow builds the package, installs and tries it, then publishes it to PyPI
  and makes the GitHub release. Check https://pypi.org/project/cppn-studio/ has the version and
  the release page has the notes. To try a release first: push `app` to `main` without the tag
  (the Run workflow button needs the workflow on `main`), then Actions -> release -> Run workflow
  publishes to TestPyPI. Try it with `uv tool install cppn-studio==X.Y.Z --index-url
  https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple --torch-backend auto`:
  uv searches the extra index first, so everything but cppn-studio comes from PyPI (TestPyPI holds
  junk uploads of real names, such as a fastapi 1.0). TestPyPI takes each version once. A project with no
  uploads yet answers 404 on its JSON API though it exists on the site
