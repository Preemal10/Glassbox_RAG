import sqlite3
from pathlib import Path

import pytest

from db.container import get_container


@pytest.fixture(autouse=True)
def clear_container_cache():
    get_container.cache_clear()
    yield
    if get_container.cache_info().currsize:
        get_container().close()
    get_container.cache_clear()


def test_container_is_cached_and_opens_sqlite_once(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("GLASSBOX_DATA_DIR", str(tmp_path))
    original_connect = sqlite3.connect
    opened: list[object] = []

    def count_connect(*args, **kwargs):
        opened.append(args[0])
        return original_connect(*args, **kwargs)

    monkeypatch.setattr("db.container.sqlite3.connect", count_connect)

    first = get_container()
    second = get_container()

    assert first is second
    assert len(opened) == 1
    assert first.sqlite_path == tmp_path / "glassbox.sqlite"
    assert first.query("PRAGMA journal_mode")[0][0] == "wal"
