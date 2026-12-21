from pathlib import Path

from mixlab import cli, db


def test_write_env_keeps_other_lines(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("FOO=1\nDATABASE_URL=old\n", encoding="utf-8")
    db.write_env(env, {"DATABASE_URL": "new", "MIXLAB_DATA_DIR": "D:/mix"})
    lines = env.read_text(encoding="utf-8").splitlines()
    assert "FOO=1" in lines
    assert "DATABASE_URL=new" in lines
    assert "DATABASE_URL=old" not in lines
    assert "MIXLAB_DATA_DIR=D:/mix" in lines


def test_migrate_without_database_url_fails(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("mixlab.config.REPO_ROOT", tmp_path)
    assert cli.main(["db", "migrate"]) == 1


def test_folder_names_are_windows_safe() -> None:
    from mixlab import layout

    assert layout.folder_name(1, "Skrillex", "Mumbai Power") == "0001 Skrillex - Mumbai Power"
    assert layout.folder_name(12, None, 'What? "Now": a/b\\c*') == "0012 What Now a b c"
    assert layout.safe_name("CON") == "_CON"
    assert layout.safe_name("trailing dots...") == "trailing dots"
    assert layout.safe_name("") == "untitled"
    assert len(layout.folder_name(3, "A" * 200, "B")) <= 5 + layout.MAX_NAME


def test_root_setting_and_override(monkeypatch, tmp_path: Path) -> None:
    from mixlab.config import load_settings

    monkeypatch.setattr("mixlab.config.REPO_ROOT", tmp_path)
    monkeypatch.setenv("MIXLAB_ROOT", str(tmp_path / "lib"))
    monkeypatch.setenv("MIXLAB_DATA_DIR", str(tmp_path / "old"))
    s = load_settings(tmp_path / "missing.env")
    assert s.root == tmp_path / "lib"
    assert s.tracks_dir == tmp_path / "lib" / "tracks"
    monkeypatch.delenv("MIXLAB_ROOT")
    assert load_settings(tmp_path / "missing.env").root != tmp_path / "old"


def test_missing_ffprobe_gives_clear_error(monkeypatch, tmp_path: Path, capsys) -> None:
    import shutil

    song = tmp_path / "song.flac"
    song.write_bytes(b"x")
    monkeypatch.setattr("mixlab.config.REPO_ROOT", tmp_path)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("MIXLAB_FFMPEG_DIR", raising=False)
    assert cli.main(["bench", str(song)]) == 2
    err = capsys.readouterr().err
    assert "ffprobe was not found" in err and "winget install Gyan.FFmpeg" in err


def test_ffmpeg_found_in_winget_links(monkeypatch, tmp_path: Path) -> None:
    import shutil

    from mixlab.pipeline import audio

    links = tmp_path / "Microsoft" / "WinGet" / "Links"
    links.mkdir(parents=True)
    (links / "ffprobe.exe").write_bytes(b"")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("MIXLAB_FFMPEG_DIR", raising=False)
    assert audio.tool("ffprobe") == str(links / "ffprobe.exe")
