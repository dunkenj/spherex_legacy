"""Local cache layout + SQLite manifest. Nothing is fetched twice.

Layout (per SPHEREx release namespace):
  <work>/cache/<release>/cutouts/<obs_id>.fits   cutout (or full) MEF, ePSF stripped
  <work>/cache/<release>/psf/<obs_id>.fits       EPSF table, once per exposure
  <work>/cache/gaia/                              Gaia query cache
  <work>/cache/manifest.sqlite                    files + archive-query bookkeeping
"""
from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import threading
import time
from pathlib import Path


def safe_name(obs_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(obs_id))


class Cache:
    def __init__(self, work: Path, release: str):
        self.root = Path(work) / "cache"
        self.release = release
        for sub in (f"{release}/cutouts", f"{release}/psf", "gaia"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        # One connection shared by the fetch thread pool: allow cross-thread use and
        # serialise every access with a lock (sqlite3 objects are not thread-safe).
        self.db = sqlite3.connect(self.root / "manifest.sqlite", check_same_thread=False, timeout=60)
        self._lock = threading.RLock()
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS files(
          key TEXT PRIMARY KEY, kind TEXT, path TEXT, status TEXT, nbytes INTEGER,
          version TEXT, mode TEXT, ra REAL, dec REAL, size_deg REAL, created REAL);
        CREATE TABLE IF NOT EXISTS queries(
          chunk TEXT PRIMARY KEY, release TEXT, collection TEXT, nrows INTEGER, created REAL);
        """)
        self.db.commit()

    # paths
    def cutout_path(self, obs_id) -> Path:
        return self.root / self.release / "cutouts" / f"{safe_name(obs_id)}.fits"

    def psf_path(self, obs_id) -> Path:
        return self.root / self.release / "psf" / f"{safe_name(obs_id)}.fits"

    @property
    def gaia_dir(self) -> Path:
        return self.root / "gaia"

    # manifest
    def has(self, key: str, kind: str = "cutout") -> bool:
        with self._lock:
            r = self.db.execute("SELECT status, path FROM files WHERE key=? AND kind=?", (key, kind)).fetchone()
        return bool(r and r[0] == "ok" and Path(r[1]).exists())     # a file removed behind our back is refetched

    def record(self, key, kind, path, status="ok", nbytes=0, version=None, mode=None, ra=None, dec=None, size=None):
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                            (key, kind, str(path), status, nbytes, version, mode, ra, dec, size, time.time()))
            self.db.commit()

    def get(self, key, kind="cutout"):
        with self._lock:
            return self.db.execute("SELECT path,status,version,mode,ra,dec,size_deg FROM files WHERE key=? AND kind=?",
                                   (key, kind)).fetchone()

    def query_done(self, chunk: str) -> bool:
        with self._lock:
            return self.db.execute("SELECT 1 FROM queries WHERE chunk=?", (chunk,)).fetchone() is not None

    def record_query(self, chunk, collection, nrows):
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO queries VALUES(?,?,?,?,?)",
                            (chunk, self.release, collection, nrows, time.time()))
            self.db.commit()

    def remove(self, key: str):
        """Delete an image's cutout and ePSF files (streaming run); the manifest marks it 'deleted'."""
        n = 0
        for p in (self.cutout_path(key), self.psf_path(key)):
            if p.exists():
                n += p.stat().st_size
                p.unlink()
        with self._lock:
            self.db.execute("UPDATE files SET status='deleted' WHERE key=? AND kind='cutout'", (key,))
            self.db.commit()
        return n

    def disk_bytes(self) -> int:
        """Bytes of image files (cutouts + ePSF tables) currently on disk."""
        n = 0
        for d in (self.root / self.release / "cutouts", self.root / self.release / "psf"):
            with os.scandir(d) as it:
                for e in it:
                    try:                                  # fetch threads rename / delete files meanwhile
                        n += e.stat().st_size
                    except FileNotFoundError:
                        pass
        return n

    def total_bytes(self) -> int:
        with self._lock:
            return self.db.execute("SELECT COALESCE(SUM(nbytes),0) FROM files WHERE status='ok'").fetchone()[0]


@contextlib.contextmanager
def atomic_path(final: Path):
    """Yield a temp path; rename onto `final` only if the block succeeds."""
    final = Path(final)
    tmp = final.with_suffix(final.suffix + f".part{os.getpid()}")
    try:
        yield tmp
        os.replace(tmp, final)
    finally:
        if tmp.exists():
            tmp.unlink()
