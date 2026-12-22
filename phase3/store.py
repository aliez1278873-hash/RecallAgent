"""Scoped facts and revision-checked dialogue dependencies on SQLite."""

import re
import uuid
from datetime import datetime, timezone

import numpy as np

from phase2.store import Scope, norm, render
from phase2.store import Store as BaseStore

EXTRA = """
CREATE TABLE IF NOT EXISTS revisions(
 u TEXT,p TEXT,rev INTEGER NOT NULL,PRIMARY KEY(u,p));
CREATE TABLE IF NOT EXISTS dialogue(
 id INTEGER PRIMARY KEY,u TEXT,p TEXT,t TEXT,q TEXT,a TEXT,stale INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS dialogue_scope ON dialogue(u,p,t);
CREATE TABLE IF NOT EXISTS links(
 turn INTEGER,mid TEXT,ver INTEGER,
 PRIMARY KEY(turn,mid,ver),FOREIGN KEY(turn) REFERENCES dialogue(id) ON DELETE CASCADE);
CREATE INDEX IF NOT EXISTS fact_link ON links(mid,ver);
"""


def mentioned(text, value):
    """Only match whole Latin values or literal CJK spans in a transcript."""
    v = norm(value)
    pat = re.escape(v)
    if v.isascii():
        pat = r"(?<![a-z0-9_])" + pat + r"(?![a-z0-9_])"
    return bool(re.search(pat, norm(text)))


class Store(BaseStore):
    """Reuse phase-two schema, connections, scoped reads and reindexing."""

    def __init__(self, path, encoder):
        """Create independent phase-three dialogue tables."""
        super().__init__(path, encoder)
        with self.db() as c:
            c.executescript(EXTRA)

    @staticmethod
    def revision(c, s):
        """Return the two revisions visible to the trusted project."""
        return tuple(
            row[0]
            for row in c.execute(
                "SELECT COALESCE((SELECT rev FROM revisions WHERE u=? AND p=?),0) UNION ALL SELECT COALESCE((SELECT rev FROM revisions WHERE u=? AND p='@global'),0)",
                (s.user, s.project, s.user),
            )
        )

    def session(self, s):
        """Resolve a focus from live references, never by replaying raw transcripts."""
        with self.db() as c:
            c.execute("BEGIN")
            ticket = self.revision(c, s)
            last = c.execute(
                "SELECT id FROM dialogue WHERE u=? AND p=? AND t=? AND stale=0 ORDER BY id DESC LIMIT 1",
                (s.user, s.project, s.thread),
            ).fetchone()
            focus = []
            if last:
                focus = [
                    tuple(r)
                    for r in c.execute(
                        """SELECT DISTINCT f.entity,f.attribute FROM links l JOIN facts f
                    ON l.mid=f.memory_id WHERE l.turn=? AND f.user_id=? AND f.project_id IN (?, '@global') AND f.status='active'""",
                        (last[0], s.user, s.project),
                    )
                ]
            return ticket, focus

    def transcript(self, s):
        """Read historical transcript rows including stale markers for this thread."""
        with self.db() as c:
            return [
                dict(r)
                for r in c.execute(
                    "SELECT q,a,stale FROM dialogue WHERE u=? AND p=? AND t=? ORDER BY id",
                    (s.user, s.project, s.thread),
                )
            ]

    def thread(self, s):
        """Read the compatible list of usable turns only."""
        return self.session(s)[0], [
            (r["q"], r["a"]) for r in self.transcript(s) if not r["stale"]
        ]

    def remember_turn(self, s, epoch, q, a, refs=()):
        """Attach fact dependencies atomically or drop an obsolete completion."""
        with self.db(True) as c:
            if self.revision(c, s) != epoch:
                return False
            cursor = c.execute(
                "INSERT INTO dialogue(u,p,t,q,a) VALUES(?,?,?,?,?)",
                (s.user, s.project, s.thread, q, a),
            )
            for mid, v in set(refs):
                row = c.execute(
                    "SELECT 1 FROM facts WHERE user_id=? AND project_id IN (?, '@global') AND memory_id=? AND version=?",
                    (s.user, s.project, mid, v),
                ).fetchone()
                if not row:
                    raise LookupError("invalid reference")
                c.execute("INSERT INTO links VALUES(?,?,?)", (cursor.lastrowid, mid, v))
            return True

    @staticmethod
    def invalidate(c, user, project, mid, delete):
        """Retire only dependent dialogue; erase all versions on explicit deletion."""
        sql = "SELECT * FROM dialogue WHERE u=?"
        args = [user]
        if project != "@global":
            sql += " AND p=?"
            args.append(project)
        versions = c.execute(
            "SELECT content FROM facts WHERE user_id=? AND project_id=? AND memory_id=?",
            (user, project, mid),
        ).fetchall()
        linked = {r[0] for r in c.execute("SELECT turn FROM links WHERE mid=?", (mid,))}
        for r in c.execute(sql, args).fetchall():
            if r["id"] in linked or (
                delete and any(mentioned(r["q"] + " " + r["a"], v[0]) for v in versions)
            ):
                if delete:
                    c.execute("DELETE FROM links WHERE turn=?", (r["id"],))
                    c.execute("DELETE FROM dialogue WHERE id=?", (r["id"],))
                else:
                    c.execute("UPDATE dialogue SET stale=1 WHERE id=?", (r["id"],))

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
        ticket=None,
    ):
        """Check the snapshot under BEGIN IMMEDIATE before modifying any version."""
        if not isinstance(s, Scope):
            raise TypeError("trusted scope required")
        if op not in ("ADD", "UPDATE", "DELETE", "NOOP"):
            raise ValueError("operation")
        if kind not in ("fact", "preference", "task", "decision", "issue", "plan") or (
            global_pref and kind != "preference"
        ):
            raise ValueError("type")
        e, a, v = norm(entity), norm(attribute), value.strip()
        if not e or not a or max(len(e), len(a)) > 80:
            raise ValueError("key")
        if op != "DELETE" and (not v or len(v) > 512):
            raise ValueError("value")
        user, p = s.user, self.project(s, global_pref)
        if op in ("ADD", "UPDATE"):
            vec = np.asarray(
                self.encoder.embed_query(
                    render(dict(entity=e, attribute=a, content=v))
                ),
                dtype="<f4",
            ).tobytes()
        with self.db(True) as c:
            if ticket is not None and ticket != self.revision(c, s):
                raise ValueError("stale request")
            old = c.execute(
                "SELECT * FROM facts WHERE user_id=? AND project_id=? AND entity=? AND attribute=? AND status='active'",
                (user, p, e, a),
            ).fetchone()
            if memory_id is not None and (not old or old["memory_id"] != memory_id):
                raise LookupError("unknown key")
            if expected_version is not None and (
                not old or old["version"] != expected_version
            ):
                raise ValueError("stale version")
            if not old and op != "ADD":
                raise LookupError("unknown target")
            if old and old["memory_type"] != kind:
                raise ValueError("type mismatch")
            if old and op != "DELETE":
                if norm(old["content"]) == norm(v):
                    return dict(
                        op="NOOP",
                        memory_id=old["memory_id"],
                        version=old["version"],
                        revision=self.revision(c, s),
                    )
                if op != "UPDATE":
                    raise ValueError("confirmation required")
            mid = old["memory_id"] if old else str(uuid.uuid4())
            ver = old["version"] + 1 if old else 1
            c.execute(
                "INSERT INTO revisions VALUES(?,?,1) ON CONFLICT(u,p) DO UPDATE SET rev=rev+1",
                (user, p),
            )
            result = dict(op=op, memory_id=mid, revision=self.revision(c, s))
            if old:
                self.invalidate(c, user, p, mid, op == "DELETE")
                if op == "DELETE":
                    c.execute(
                        "DELETE FROM facts WHERE user_id=? AND project_id=? AND memory_id=?",
                        (user, p, mid),
                    )
                    return result
                c.execute(
                    "UPDATE facts SET status='superseded' WHERE user_id=? AND project_id=? AND memory_id=? AND status='active'",
                    (user, p, mid),
                )
            now = datetime.now(timezone.utc).isoformat()
            c.execute(
                "INSERT INTO facts VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    user,
                    p,
                    mid,
                    e,
                    a,
                    kind,
                    v,
                    old["created_at"] if old else now,
                    now,
                    s.thread,
                    ver,
                    "active",
                    vec,
                    self.encoder.name,
                ),
            )
            return dict(**result, version=ver)
