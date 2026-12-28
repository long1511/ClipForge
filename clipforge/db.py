"""SQLite storage. One connection guarded by a lock: the worker and the API share it."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS characters (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS templates (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    body TEXT NOT NULL,
    created_at REAL NOT NULL,
    UNIQUE (name, version)
);
CREATE TABLE IF NOT EXISTS storyboards (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    style TEXT NOT NULL,
    aspect_ratio TEXT NOT NULL,
    negative_prompt TEXT NOT NULL DEFAULT '',
    template_name TEXT,
    enhance INTEGER NOT NULL DEFAULT 0,
    seed INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS scenes (
    id TEXT PRIMARY KEY,
    storyboard_id TEXT NOT NULL REFERENCES storyboards(id),
    position INTEGER NOT NULL,
    action TEXT NOT NULL,
    camera TEXT NOT NULL DEFAULT '',
    dialogue TEXT NOT NULL DEFAULT '',
    duration REAL NOT NULL,
    character_ids TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    storyboard_id TEXT NOT NULL REFERENCES storyboards(id),
    status TEXT NOT NULL,
    budget_usd REAL NOT NULL,
    spent_usd REAL NOT NULL DEFAULT 0,
    callback_url TEXT,
    error TEXT,
    output_path TEXT,
    subtitles_path TEXT,
    report TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    scene_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    cache_key TEXT NOT NULL,
    status TEXT NOT NULL,
    path TEXT,
    cost_usd REAL NOT NULL DEFAULT 0,
    qc TEXT,
    error TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS clip_cache (
    cache_key TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    has_audio INTEGER NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS prompt_cache (
    cache_key TEXT PRIMARY KEY,
    enhanced TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS webhook_events (
    idempotency_key TEXT PRIMARY KEY,
    job_ids TEXT NOT NULL,
    received_at REAL NOT NULL
);
"""


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class Database:
    def __init__(self, path: Path | str):
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def one(self, sql: str, params: tuple | list = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
        return dict(row) if row else None

    def all(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def transaction(self, statements: list[tuple[str, tuple]]) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for sql, params in statements:
                    self._conn.execute(sql, params)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ---- characters / templates -------------------------------------------------
    def add_character(self, name: str, description: str) -> dict:
        cid = new_id()
        self.execute(
            "INSERT INTO characters (id, name, description, created_at) VALUES (?, ?, ?, ?)",
            (cid, name, description, time.time()),
        )
        return self.one("SELECT * FROM characters WHERE id = ?", (cid,))  # type: ignore[return-value]

    def characters_by_ids(self, ids: list[str]) -> dict[str, dict]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self.all(f"SELECT * FROM characters WHERE id IN ({marks})", ids)
        return {r["id"]: r for r in rows}

    def add_template(self, name: str, body: str) -> dict:
        tid = new_id()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS v FROM templates WHERE name = ?", (name,)
                ).fetchone()
                version = row["v"] + 1
                self._conn.execute(
                    "INSERT INTO templates (id, name, version, body, created_at) VALUES (?, ?, ?, ?, ?)",
                    (tid, name, version, body, time.time()),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return self.one("SELECT * FROM templates WHERE id = ?", (tid,))  # type: ignore[return-value]

    def latest_template(self, name: str) -> dict | None:
        return self.one(
            "SELECT * FROM templates WHERE name = ? ORDER BY version DESC LIMIT 1", (name,)
        )

    # ---- storyboards ------------------------------------------------------------
    def add_storyboard(self, data: dict, scenes: list[dict]) -> str:
        sid = new_id()
        statements: list[tuple[str, tuple]] = [(
            "INSERT INTO storyboards (id, title, style, aspect_ratio, negative_prompt, template_name,"
            " enhance, seed, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (sid, data["title"], data["style"], data["aspect_ratio"], data.get("negative_prompt", ""),
             data.get("template_name"), int(bool(data.get("enhance"))), int(data.get("seed", 0)), time.time()),
        )]
        for pos, sc in enumerate(scenes):
            statements.append((
                "INSERT INTO scenes (id, storyboard_id, position, action, camera, dialogue, duration,"
                " character_ids) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (new_id(), sid, pos, sc["action"], sc.get("camera", ""), sc.get("dialogue", ""),
                 float(sc["duration"]), json.dumps(sc.get("character_ids", []))),
            ))
        self.transaction(statements)
        return sid

    def storyboard(self, sid: str) -> dict | None:
        sb = self.one("SELECT * FROM storyboards WHERE id = ?", (sid,))
        if sb is None:
            return None
        scenes = self.all("SELECT * FROM scenes WHERE storyboard_id = ? ORDER BY position", (sid,))
        for sc in scenes:
            sc["character_ids"] = json.loads(sc["character_ids"])
        sb["scenes"] = scenes
        sb["enhance"] = bool(sb["enhance"])
        return sb

    # ---- jobs -------------------------------------------------------------------
    def add_job(self, storyboard_id: str, budget_usd: float, callback_url: str | None) -> str:
        jid = new_id()
        now = time.time()
        self.execute(
            "INSERT INTO jobs (id, storyboard_id, status, budget_usd, callback_url, created_at, updated_at)"
            " VALUES (?, ?, 'queued', ?, ?, ?, ?)",
            (jid, storyboard_id, budget_usd, callback_url, now, now),
        )
        return jid

    def job(self, jid: str) -> dict | None:
        job = self.one("SELECT * FROM jobs WHERE id = ?", (jid,))
        if job and job.get("report"):
            job["report"] = json.loads(job["report"])
        return job

    def update_job(self, jid: str, **fields: Any) -> None:
        if "report" in fields and not isinstance(fields["report"], (str, type(None))):
            fields["report"] = json.dumps(fields["report"])
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in fields)
        self.execute(f"UPDATE jobs SET {cols} WHERE id = ?", [*fields.values(), jid])

    def claim_next_job(self) -> str | None:
        row = self.one(
            "UPDATE jobs SET status = 'running', updated_at = ? WHERE id = ("
            " SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1"
            ") RETURNING id",
            (time.time(),),
        )
        return row["id"] if row else None

    def requeue_interrupted(self) -> int:
        cur = self.execute("UPDATE jobs SET status = 'queued' WHERE status = 'running'")
        return cur.rowcount

    def add_clip(self, **fields: Any) -> None:
        fields.setdefault("id", new_id())
        fields.setdefault("created_at", time.time())
        if "qc" in fields and fields["qc"] is not None and not isinstance(fields["qc"], str):
            fields["qc"] = json.dumps(fields["qc"])
        cols = ", ".join(fields)
        marks = ", ".join("?" * len(fields))
        self.execute(f"INSERT INTO clips ({cols}) VALUES ({marks})", list(fields.values()))

    def clips_for_job(self, jid: str) -> list[dict]:
        rows = self.all("SELECT * FROM clips WHERE job_id = ? ORDER BY created_at", (jid,))
        for r in rows:
            if r.get("qc"):
                r["qc"] = json.loads(r["qc"])
        return rows

    # ---- caches -----------------------------------------------------------------
    def cached_clip(self, key: str) -> dict | None:
        row = self.one("SELECT * FROM clip_cache WHERE cache_key = ?", (key,))
        if row and not Path(row["path"]).is_file():
            self.execute("DELETE FROM clip_cache WHERE cache_key = ?", (key,))
            return None
        return row

    def put_clip_cache(self, key: str, path: str, has_audio: bool) -> None:
        self.execute(
            "INSERT OR REPLACE INTO clip_cache (cache_key, path, has_audio, created_at) VALUES (?, ?, ?, ?)",
            (key, path, int(has_audio), time.time()),
        )

    def cached_prompt(self, key: str) -> str | None:
        row = self.one("SELECT enhanced FROM prompt_cache WHERE cache_key = ?", (key,))
        return row["enhanced"] if row else None

    def put_prompt_cache(self, key: str, enhanced: str) -> None:
        self.execute(
            "INSERT OR REPLACE INTO prompt_cache (cache_key, enhanced, created_at) VALUES (?, ?, ?)",
            (key, enhanced, time.time()),
        )

    # ---- webhook idempotency ----------------------------------------------------
    def webhook_seen(self, key: str) -> list[str] | None:
        row = self.one("SELECT job_ids FROM webhook_events WHERE idempotency_key = ?", (key,))
        return json.loads(row["job_ids"]) if row else None

    def record_webhook(self, key: str, job_ids: list[str]) -> bool:
        """Returns False when another request already used this key."""
        try:
            self.execute(
                "INSERT INTO webhook_events (idempotency_key, job_ids, received_at) VALUES (?, ?, ?)",
                (key, json.dumps(job_ids), time.time()),
            )
            return True
        except sqlite3.IntegrityError:
            return False
