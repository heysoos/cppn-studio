import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("leftovers", Path(__file__).parent.parent / "scripts" / "leftovers.py")
leftovers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leftovers)

VENV = r'"C:\x\cppn-maker\.venv\Scripts'


def test_windowless_engines_are_found_with_their_port():
    cmd = VENV + r'\python.exe" -m cppn_studio.cli app --no-window --port 8773'
    assert leftovers.kind(cmd) == "engine"
    assert leftovers.port_of(cmd) == 8773
    assert leftovers.kind(VENV + r'\cppn-studio.exe" app --no-window') == "engine"


def test_the_native_app_and_mcp_servers_are_never_touched():
    assert leftovers.kind(VENV + r'\cppn-studio-app.exe"') is None
    assert leftovers.kind(VENV + r'\cppn-studio.exe" mcp') is None
    assert leftovers.kind(r'python.exe ' + VENV + r'\cppn-studio.exe" mcp') is None


def test_only_the_top_headless_playwright_browser_is_found():
    top = r"C:\Users\u\AppData\Local\ms-playwright\chromium-1248\chrome-win64\chrome.exe --headless=new --remote-debugging-port=9372"
    assert leftovers.kind(top) == "browser"
    assert leftovers.kind(top + " --type=renderer") is None
    assert leftovers.kind(r'"C:\Program Files\Google\Chrome\Application\chrome.exe" --headless') is None


def test_test_runs_are_found():
    assert leftovers.kind(VENV + r'\python.exe" -m pytest -q') == "tests"
    assert leftovers.kind(r'node npx-cli.js vitest run') == "tests"


def test_shells_that_started_an_engine_are_not_listed_twice():
    assert leftovers.kind(r'"C:\Program Files\Git\bin\bash.exe" -c "python -m cppn_studio.cli app --no-window"') is None


def test_a_control_character_in_some_command_line_does_not_stop_the_listing():
    rows = leftovers.parse('[{"ProcessId":1,"CommandLine":"python -c \x1b[0m"},{"ProcessId":2,"CommandLine":null}]')
    assert [r["ProcessId"] for r in rows] == [1]
