"""Scoped SQLite facts. A new connection per operation, no shared vector cache."""

import json
import re
import sqlite3
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np


def norm(text):
    """Canonicalize Unicode, case and whitespace without semantic merging."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass(frozen=True)
class Scope:
    """Trusted host identity and session handles."""

    user: str
    project: str
    thread: str

    def __post_init__(self):
        """Reject blank identifiers and reserved namespace characters."""
        for x in (self.user, self.project, self.thread):
            if not isinstance(x, str) or not re.fullmatch(r"[\w.-]{1,80}", x):
                raise ValueError("Invalid scope")

    @property
    def key(self):
        """Serialize a collision-free checkpoint key."""
        return json.dumps([self.user, self.project, self.thread], ensure_ascii=False)


SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS facts(
 user_id TEXT NOT NULL, project_id TEXT NOT NULL, memory_id TEXT NOT NULL,
 entity TEXT NOT NULL, attribute TEXT NOT NULL, memory_type TEXT NOT NULL,
 content TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
 source_thread_id TEXT NOT NULL, version INTEGER NOT NULL,
 status TEXT CHECK(status IN ('active','superseded')), embedding BLOB NOT NULL,
 model TEXT NOT NULL, PRIMARY KEY(user_id,project_id,memory_id,version));
CREATE UNIQUE INDEX IF NOT EXISTS one_live ON facts(user_id,project_id,entity,attribute)
 WHERE status='active';
CREATE TABLE IF NOT EXISTS turns(user_id TEXT,project_id TEXT,thread_id TEXT,question TEXT,answer TEXT);
CREATE TABLE IF NOT EXISTS epochs(user_id TEXT PRIMARY KEY,rev INTEGER);
"""


def render(row):
    """Render one fact for embedding and context packing."""
    return f"{row['entity']} {row['attribute']}: {row['content']}"


class Store:
    """SQLite repository with versioned values and colocated vectors."""

    def __init__(self, path, encoder):
        """Initialize the schema without replacing existing data."""
        self.path = path
        self.encoder = encoder
        with self.db() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def db(self, write=False):
        """Commit the complete unit of work or roll back and close."""
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA secure_delete=ON")
            if write:
                c.execute("BEGIN IMMEDIATE")
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            c.close()

    @staticmethod
    def project(s, global_pref):
        """Select the reserved personal namespace only on host request."""
        return "@global" if global_pref else s.project

    def rows(
        self, s, *, history=False, global_pref=False, memory_id=None, vectors=False
    ):
        """Read active facts or their complete history within a single scope."""
        sql = "SELECT * FROM facts WHERE user_id=? AND project_id=?"
        params = [s.user, self.project(s, global_pref)]
        if memory_id is not None:
            sql += " AND memory_id=?"
            params.append(memory_id)
        if not history:
            sql += " AND status='active'"
        with self.db() as c:
            rows = [dict(x) for x in c.execute(sql + " ORDER BY rowid", params)]
        if not vectors:
            for r in rows:
                r.pop("embedding")
        return rows

    def change(
        self,
        s,
        op,
        entity,
        attribute,
        value="",
        *,
        kind="fact",
        memory_id=None,
        global_pref=False,
        expected_version=None,
    ):
        """Apply a validated transition under a SQLite writer lock."""
        if op not in ("ADD", "UPDATE", "DELETE", "NOOP"):
            raise ValueError("unknown operation")
        if kind not in ("fact", "preference", "task", "decision", "issue", "plan"):
            raise ValueError("bad type")
        if global_pref and kind != "preference":
            raise ValueError("only preferences can be global")
        entity, attribute, value = norm(entity), norm(attribute), value.strip()
        if not entity or not attribute or max(len(entity), len(attribute)) > 80:
            raise ValueError("bad key")
        if op != "DELETE" and (not value or len(value) > 512):
            raise ValueError("bad content")
        project = self.project(s, global_pref)
        scope = (s.user, project)
        if op in ("ADD", "UPDATE"):
            vec = np.asarray(
                self.encoder.embed_query(f"{entity} {attribute}: {value}"), dtype="<f4"
            ).tobytes()
        with self.db(True) as c:
            old = c.execute(
                "SELECT * FROM facts WHERE user_id=? AND project_id=? AND entity=? AND attribute=? AND status='active'",
                (*scope, entity, attribute),
            ).fetchone()
            if memory_id is not None and (not old or old["memory_id"] != memory_id):
                raise LookupError("not found")
            if expected_version is not None and (
                not old or old["version"] != expected_version
            ):
                raise ValueError("stale version")
            if not old and op != "ADD":
                raise LookupError("not found")
            if old and op != "DELETE":
                if norm(old["content"]) == norm(value) and old["memory_type"] == kind:
                    return dict(
                        op="NOOP", memory_id=old["memory_id"], version=old["version"]
                    )
                if op != "UPDATE" or old["memory_type"] != kind:
                    raise ValueError(
                        "conflict: confirm correction or use a separate attribute"
                    )
            now = datetime.now(timezone.utc).isoformat()
            key = old["memory_id"] if old else str(uuid.uuid4())
            version = old["version"] + 1 if old else 1
            if old:
                # Conservatively drop all user transcripts that may quote the outdated fact.
                if global_pref:
                    c.execute("DELETE FROM turns WHERE user_id=?", (s.user,))
                else:
                    c.execute(
                        "DELETE FROM turns WHERE user_id=? AND project_id=?", scope
                    )
                c.execute(
                    "INSERT INTO epochs VALUES(?,1) ON CONFLICT(user_id) DO UPDATE SET rev=rev+1",
                    (s.user,),
                )
                if op == "DELETE":
                    c.execute(
                        "DELETE FROM facts WHERE user_id=? AND project_id=? AND memory_id=?",
                        (*scope, key),
                    )
                    return dict(op="DELETE", memory_id=key)
                c.execute(
                    "UPDATE facts SET status='superseded' WHERE user_id=? AND project_id=? AND memory_id=? AND status='active'",
                    (*scope, key),
                )
            c.execute(
                "INSERT INTO facts VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    *scope,
                    key,
                    entity,
                    attribute,
                    kind,
                    value,
                    old["created_at"] if old else now,
                    now,
                    s.thread,
                    version,
                    "active",
                    vec,
                    self.encoder.name,
                ),
            )
            return dict(op=op, memory_id=key, version=version)

    def reindex(self, s, global_pref=False):
        """Regenerate all vectors in the specified namespace atomically."""
        with self.db(True) as c:
            args = (s.user, self.project(s, global_pref))
            rows = c.execute(
                "SELECT * FROM facts WHERE user_id=? AND project_id=?", args
            ).fetchall()
            for row, v in zip(
                rows,
                self.encoder.embed_documents([render(r) for r in rows]),
                strict=True,
            ):
                c.execute(
                    "UPDATE facts SET embedding=?,model=? WHERE user_id=? AND project_id=? AND memory_id=? AND version=?",
                    (
                        np.asarray(v, dtype="<f4").tobytes(),
                        self.encoder.name,
                        *args,
                        row["memory_id"],
                        row["version"],
                    ),
                )
            return len(rows)

    def thread(self, s):
        """Read a consistent revision and completed transcript."""
        with self.db() as c:
            c.execute("BEGIN")
            epoch = c.execute(
                "SELECT rev FROM epochs WHERE user_id=?", (s.user,)
            ).fetchone()
            rows = c.execute(
                "SELECT question,answer FROM turns WHERE user_id=? AND project_id=? AND thread_id=? ORDER BY rowid",
                (s.user, s.project, s.thread),
            )
            return (epoch[0] if epoch else 0), [tuple(r) for r in rows]

    def remember_turn(self, s, epoch, q, a):
        """Reject late transcript writes after an invalidation."""
        with self.db(True) as c:
            current = c.execute(
                "SELECT rev FROM epochs WHERE user_id=?", (s.user,)
            ).fetchone()
            if epoch == (current[0] if current else 0):
                c.execute(
                    "INSERT INTO turns VALUES(?,?,?,?,?)",
                    (s.user, s.project, s.thread, q, a),
                )
