import atexit
import sqlite3
from collections.abc import Sequence
from functools import cache

from core.config import Settings


class Container:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path = self.settings.data_dir / "glassbox.sqlite"
        self.sqlite = sqlite3.connect(
            self.sqlite_path,
            check_same_thread=False,
        )
        self.sqlite.row_factory = sqlite3.Row
        self.sqlite.execute("PRAGMA journal_mode=WAL")
        self._closed = False

    def execute(
        self,
        statement: str,
        parameters: Sequence[object] = (),
    ) -> sqlite3.Cursor:
        cursor = self.sqlite.execute(statement, parameters)
        self.sqlite.commit()
        return cursor

    def query(
        self,
        statement: str,
        parameters: Sequence[object] = (),
    ) -> list[sqlite3.Row]:
        return self.sqlite.execute(statement, parameters).fetchall()

    def close(self) -> None:
        if not self._closed:
            self.sqlite.close()
            self._closed = True


@cache
def get_container() -> Container:
    container = Container()
    atexit.register(container.close)
    return container
