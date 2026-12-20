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
