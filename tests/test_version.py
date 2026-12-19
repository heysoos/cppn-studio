import json
from pathlib import Path

import pytest

import cppn_studio
from cppn_studio.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_prints_the_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"cppn-studio {cppn_studio.__version__}"


def test_the_ui_has_the_engine_version():
    package = json.loads((ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))
    assert package["version"] == cppn_studio.__version__


def test_the_readme_installs_from_pypi_and_names_no_version():
    """Install steps that never change between releases; PyPI shows the README, so links are absolute."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "uv tool install cppn-studio --torch-backend auto" in readme
    assert cppn_studio.__version__ not in readme
    assert "](docs/" not in readme and 'src="docs/' not in readme and "](LICENSE)" not in readme


def test_the_mcp_server_reports_this_version():
    from cppn_studio.mcp.server import Server

    reply = Server(studio=None).handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert reply["result"]["serverInfo"]["version"] == cppn_studio.__version__


def test_the_ui_lockfile_has_this_version():
    lock = json.loads((ROOT / "frontend" / "package-lock.json").read_text(encoding="utf-8"))
    assert lock["version"] == lock["packages"][""]["version"] == cppn_studio.__version__


def test_the_changelog_describes_this_version():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"\n## {cppn_studio.__version__}" in changelog


# commands the UI sends that make no sense over MCP (paste needs the UI's copy)
UI_ONLY_COMMANDS = {"paste_layers"}


def test_every_command_and_tool_is_in_the_mcp_reference():
    from cppn_studio.app.session import Session
    from cppn_studio.mcp.studio import TOOLS

    reference = (ROOT / "docs" / "mcp.md").read_text(encoding="utf-8")
    ops = {name[len("_op_"):] for name in dir(Session) if name.startswith("_op_")} - UI_ONLY_COMMANDS
    tools = {tool["name"] for tool in TOOLS}
    assert sorted(name for name in ops | tools if f"`{name}`" not in reference) == []
