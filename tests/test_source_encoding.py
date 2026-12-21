from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_every_python_source_is_utf8():
    """Python rejects a file with non-UTF-8 bytes when it compiles it (on install, or run as a script)."""
    files = [*ROOT.joinpath("src").rglob("*.py"), *ROOT.joinpath("tests").rglob("*.py"), *ROOT.joinpath("scripts").glob("*.py")]
    bad = []
    for path in files:
        try:
            path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            bad.append(str(path.relative_to(ROOT)))
    assert files and not bad
