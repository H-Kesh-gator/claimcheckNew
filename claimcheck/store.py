"""SQLite storage: labels, chunks, full-text index, and an audit log of checks and reviews."""

import json
import sqlite3
import threading
from datetime import datetime, timezone

import numpy as np

from .models import Chunk, Report, Section

SCHEMA = """
CREATE TABLE IF NOT EXISTS drugs (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    manufacturer TEXT,
    effective_date TEXT,
    source TEXT NOT NULL,
    embedder TEXT NOT NULL,
    version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    drug_id INTEGER NOT NULL REFERENCES drugs(id) ON DELETE CASCADE,
    section TEXT NOT NULL,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_drug_section ON chunks(drug_id, section, position);
CREATE TABLE IF NOT EXISTS sections (
    drug_id INTEGER NOT NULL REFERENCES drugs(id) ON DELETE CASCADE,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (drug_id, section)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS checks (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    drug_id INTEGER NOT NULL REFERENCES drugs(id),
    cache_key TEXT NOT NULL,
    cacheable INTEGER NOT NULL,
    copy_text TEXT NOT NULL,
    report TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_checks_cache ON checks(cache_key, created_at);
CREATE TABLE IF NOT EXISTS check_claims (
    check_id TEXT NOT NULL REFERENCES checks(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    claim TEXT NOT NULL,
    label TEXT NOT NULL,
    section TEXT,
    needs_review INTEGER NOT NULL,
    PRIMARY KEY (check_id, position)
);
CREATE TABLE IF NOT EXISTS reviews (
    check_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    label TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (check_id, position),
    FOREIGN KEY (check_id, position) REFERENCES check_claims(check_id, position) ON DELETE CASCADE
);
"""
SCHEMA_VERSION = 2


class Store:
    """One connection guarded by a lock, because API worker threads share it."""

    def __init__(self, path: str):
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        is_new = not self._db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        if not is_new and version != SCHEMA_VERSION:
            raise SystemExit(f"{path} is from an older version. Delete it and run "
                             "claimcheck.ingest again.")
        self._db.executescript(SCHEMA)
        self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self) -> None:
        self._db.close()

    def _all(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    # Labels

    def save_label(self, *, name: str, manufacturer: str, effective_date: str, source: str,
                   embedder: str, version: str, sections: dict[Section, str],
                   chunks: list[tuple[Section, str]], vectors: np.ndarray) -> None:
        """Insert or replace one label in a single transaction."""
        with self._lock, self._db:
            self._db.execute(
                """INSERT INTO drugs(name, manufacturer, effective_date, source, embedder, version)
                   VALUES (?,?,?,?,?,?)
                   ON CONFLICT(name) DO UPDATE SET manufacturer=excluded.manufacturer,
                     effective_date=excluded.effective_date, source=excluded.source,
                     embedder=excluded.embedder, version=excluded.version""",
                (name, manufacturer, effective_date, source, embedder, version),
            )
            drug_id = self._db.execute("SELECT id FROM drugs WHERE name=?", (name,)).fetchone()["id"]
            self._db.execute(
                "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE drug_id=?)",
                (drug_id,),
            )
            self._db.execute("DELETE FROM chunks WHERE drug_id=?", (drug_id,))
            self._db.execute("DELETE FROM sections WHERE drug_id=?", (drug_id,))
            self._db.executemany(
                "INSERT INTO sections VALUES (?,?,?)",
                [(drug_id, s.value, t) for s, t in sections.items()],
            )
            for position, ((section, text), vector) in enumerate(zip(chunks, vectors, strict=True)):
                row = self._db.execute(
                    "INSERT INTO chunks(drug_id, section, position, text, embedding) VALUES (?,?,?,?,?)",
                    (drug_id, section.value, position, text, vector.astype(np.float32).tobytes()),
                )
                self._db.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?,?)",
                                 (row.lastrowid, text))

    def drugs(self) -> list[dict]:
        return [dict(r) for r in self._all(
            """SELECT d.name, d.manufacturer, d.effective_date, d.source, COUNT(c.id) AS chunks
               FROM drugs d LEFT JOIN chunks c ON c.drug_id = d.id
               GROUP BY d.id ORDER BY d.name""")]

    def find_drug(self, name: str) -> dict | None:
        rows = self._all("SELECT * FROM drugs WHERE name=?", (name.strip(),))
        return dict(rows[0]) if rows else None

    def embedders(self) -> set[str]:
        return {r["embedder"] for r in self._all("SELECT DISTINCT embedder FROM drugs")}

    def section_text(self, drug_id: int, section: Section) -> str:
        rows = self._all("SELECT text FROM sections WHERE drug_id=? AND section=?",
                         (drug_id, section.value))
        return rows[0]["text"] if rows else ""

    # Search

    def keyword_ranking(self, drug_id: int, query_words: list[str], limit: int) -> list[int]:
        if not query_words:
            return []
        match = " OR ".join(f'"{w}"' for w in dict.fromkeys(query_words))
        return [r["id"] for r in self._all(
            """SELECT c.id FROM chunks_fts f JOIN chunks c ON c.id = f.rowid
               WHERE chunks_fts MATCH ? AND c.drug_id = ?
               ORDER BY bm25(chunks_fts), c.id LIMIT ?""", (match, drug_id, limit))]

    def vectors(self, drug_id: int) -> tuple[list[int], np.ndarray]:
        rows = self._all("SELECT id, embedding FROM chunks WHERE drug_id=? ORDER BY id", (drug_id,))
        if not rows:
            return [], np.zeros((0, 1), dtype=np.float32)
        return [r["id"] for r in rows], np.stack(
            [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])

    def chunks(self, ids: list[int]) -> dict[int, Chunk]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self._all(f"SELECT id, section, text FROM chunks WHERE id IN ({marks})", tuple(ids))
        return {r["id"]: Chunk(id=r["id"], section=r["section"], text=r["text"]) for r in rows}

    # Audit log, which doubles as the exact-match cache

    def save_check(self, drug_id: int, cache_key: str, copy_text: str, report: Report) -> None:
        # A report containing a failed check must not be served again from cache.
        cacheable = not any(v.needs_review for v in report.verdicts)
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO checks VALUES (?,?,?,?,?,?,?)",
                (report.id, datetime.now(timezone.utc).isoformat(), drug_id, cache_key,
                 int(cacheable), copy_text, report.model_dump_json()),
            )
            self._db.executemany(
                "INSERT INTO check_claims VALUES (?,?,?,?,?,?)",
                [(report.id, i, v.claim, v.label.value, v.section and v.section.value,
                  int(v.needs_review)) for i, v in enumerate(report.verdicts)],
            )

    def cached_check(self, cache_key: str) -> Report | None:
        rows = self._all(
            """SELECT report FROM checks WHERE cache_key=? AND cacheable=1
               ORDER BY created_at DESC LIMIT 1""", (cache_key,))
        return Report(**{**json.loads(rows[0]["report"]), "cached": True}) if rows else None

    def get_check(self, check_id: str) -> Report | None:
        rows = self._all("SELECT report FROM checks WHERE id=?", (check_id,))
        return Report(**json.loads(rows[0]["report"])) if rows else None

    def stats(self) -> list[dict]:
        """How often each drug's copy fails, across every saved check."""
        return [dict(r) for r in self._all(
            """SELECT d.name AS drug, COUNT(DISTINCT k.id) AS checks, COUNT(*) AS claims,
                      SUM(c.label = 'supported') AS supported,
                      SUM(c.label = 'contradicted') AS contradicted,
                      SUM(c.label = 'not_enough_evidence') AS not_enough_evidence,
                      SUM(c.needs_review) AS needs_review
               FROM check_claims c
               JOIN checks k ON k.id = c.check_id
               JOIN drugs d ON d.id = k.drug_id
               GROUP BY d.id ORDER BY contradicted DESC, d.name""")]

    # Human reviews

    def save_review(self, check_id: str, position: int, label: str, note: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                """INSERT INTO reviews VALUES (?,?,?,?,?)
                   ON CONFLICT(check_id, position) DO UPDATE SET
                     label=excluded.label, note=excluded.note, created_at=excluded.created_at""",
                (check_id, position, label, note, datetime.now(timezone.utc).isoformat()))

    def reviewed_claims(self) -> list[dict]:
        """Human decisions in the evaluation file format, newest decision per claim."""
        rows = self._all(
            """SELECT d.name AS drug, c.claim, r.label, c.label AS predicted, c.section,
                      MAX(r.created_at) AS reviewed_at
               FROM reviews r
               JOIN check_claims c ON c.check_id = r.check_id AND c.position = r.position
               JOIN checks k ON k.id = r.check_id
               JOIN drugs d ON d.id = k.drug_id
               GROUP BY d.id, c.claim ORDER BY reviewed_at""")
        return [dict(r) for r in rows]
