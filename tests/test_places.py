"""The folders the file dialogs start in, and the projects opened lately."""

from cppn_studio.app.places import Places


def test_projects_and_exports_each_remember_their_own_folder(tmp_path):
    places = Places(tmp_path / "home")
    assert places.folder("open") is None
    places.remember("save", str(tmp_path / "work" / "a.cppn"))
    places.remember("export", str(tmp_path / "renders" / "a.tif"))
    assert places.folder("open") == str(tmp_path / "work")  # opening and saving share a folder
    assert places.folder("save") == str(tmp_path / "work")
    assert places.folder("export") == str(tmp_path / "renders")
    places.remember("layers_dir", str(tmp_path / "layers"))  # a chosen folder is the folder itself
    assert places.folder("export") == str(tmp_path / "layers")
    # and they last from one run to the next
    assert Places(tmp_path / "home").folder("open") == str(tmp_path / "work")


def test_a_damaged_file_starts_over(tmp_path):
    (tmp_path / "places.json").write_text("{not json")
    places = Places(tmp_path)
    assert places.folder("open") is None
    places.remember("open", str(tmp_path / "x.cppn"))
    assert places.folder("open") == str(tmp_path)


def test_recent_projects_are_newest_first_without_repeats_or_missing_files(tmp_path):
    places = Places(tmp_path / "home")
    files = [tmp_path / f"p{i}.cppn" for i in range(12)]
    for f in files:
        f.write_bytes(b"")
        places.add_recent(str(f))
    places.add_recent(str(files[3]))  # opened again: back to the top, not listed twice
    recent = places.recent()
    assert recent[0] == str(files[3]) and len(recent) == 10 and len(set(recent)) == 10
    files[11].unlink()  # moved or deleted since: not offered
    assert str(files[11]) not in Places(tmp_path / "home").recent()
