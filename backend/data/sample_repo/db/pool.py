"""A tiny connection-pool + migration runner over sqlite3."""

import glob
import os
import sqlite3
import threading
from queue import Queue


class ConnectionPool:
    """A fixed-size pool of reusable SQLite connections.

    Hands out connections via `acquire()` and returns them with `release()`.
    Bounds concurrency so a burst of requests can't open unlimited handles.
    """

    def __init__(self, path: str, size: int = 5):
        self._path = path
        self._pool: Queue = Queue(maxsize=size)
        self._lock = threading.Lock()
        for _ in range(size):
            self._pool.put(self._new_conn())

    def _new_conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, check_same_thread=False)

    def acquire(self) -> sqlite3.Connection:
        return self._pool.get()

    def release(self, conn: sqlite3.Connection) -> None:
        self._pool.put(conn)


def connect_pool(path: str, size: int = 5) -> ConnectionPool:
    """Open a database connection pool of the given size."""
    return ConnectionPool(path, size)


def run_migration(conn: sqlite3.Connection, migrations_dir: str) -> int:
    """Apply any *.sql migration files that haven't run yet.

    Tracks applied filenames in a `_migrations` table so re-running is a no-op.
    Returns the number of migrations applied this call.
    """
    conn.execute("CREATE TABLE IF NOT EXISTS _migrations (name TEXT PRIMARY KEY)")
    applied = {r[0] for r in conn.execute("SELECT name FROM _migrations")}
    count = 0
    for path in sorted(glob.glob(os.path.join(migrations_dir, "*.sql"))):
        name = os.path.basename(path)
        if name in applied:
            continue
        with open(path) as f:
            conn.executescript(f.read())
        conn.execute("INSERT INTO _migrations (name) VALUES (?)", (name,))
        conn.commit()
        count += 1
    return count
