"""Retrieval ablations. Insecure baselines only exist inside this synthetic benchmark."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

import numpy as np
from langgraph.store.memory import InMemoryStore

from .encoder import tokens
from .retrieval import retrieve, select
from .store import render
from .tasks import OUT, MiniLM, Store, cases, scope, seed


class Arm:
    """A synthetic comparison condition, never used in the CLI."""

    def __init__(self, folder, code, case_id, encoder):
        """Create or reopen only this task's storage."""
        self.code = code
        self.enc = encoder
        self.path = Path(folder) / (code + case_id + ".sqlite")
        if code == "A":
            self.mem = InMemoryStore()
        elif code in "BCD":
            with closing(sqlite3.connect(self.path)) as c:
                c.execute("CREATE TABLE IF NOT EXISTS items(u,p,payload,vec)")
        else:
            self.db = Store(self.path, encoder)

    def put(self, case):
        """Replay changes and record the actual operation type."""
        actions = []
        if self.code in "EF":
            seed(self.db, case)
            for t in case["turns"]:
                op = "ADD" if t["op"] == "NOOP" else t["op"]
                actions.append(
                    self.db.change(
                        scope(t), op, t["entity"], t["attribute"], t["value"]
                    )
                )
            return actions
        # Append-only simulation of the no-ID writer. It has no delete operation.
        for i, t in enumerate(case["initial"] + case["turns"]):
            if t.get("op") == "DELETE":
                actions.append({"op": "unsupported"})
                continue
            r = {k: t[k] for k in ["user_id", "project_id", "entity", "attribute"]}
            r.update(content=t["value"], version=1, memory_id=str(i))
            if self.code == "A":
                self.mem.put(("memories", t["user_id"]), str(i), r)
            else:
                vec = (
                    np.asarray(self.enc.embed_query(render(r)), dtype="<f4").tobytes()
                    if self.code in "CD"
                    else None
                )
                with closing(sqlite3.connect(self.path)) as c, c:
                    c.execute(
                        "INSERT INTO items VALUES(?,?,?,?)",
                        (t["user_id"], t["project_id"], json.dumps(r), vec),
                    )
            if "op" in t:
                actions.append({"op": "ADD"})
        return actions

    def query(self, req):
        """Measure search through context packing before snapshot reporting."""
        q = req["text"]
        s = scope(req)
        if self.code in "EF":
            options = (
                dict(k=10, budget=100000, threshold=-1, mode="A")
                if self.code == "E"
                else {}
            )
            result = retrieve(self.db, s, q, history=req["history"], **options)
            return dict(active=self.db.rows(s), **result)
        start = time.perf_counter()
        if self.code == "A":
            data = self.mem.search(("memories", s.user), query=str([q]), limit=10)
            rows = [m.value for m in data]
        else:
            with closing(sqlite3.connect(self.path)) as c:
                sql = "SELECT payload,vec FROM items WHERE u=?"
                args = [s.user]
                if self.code == "D":
                    sql += " AND p=?"
                    args.append(s.project)
                rows = [
                    dict(json.loads(x), embedding=v)
                    for x, v in c.execute(sql + " ORDER BY rowid", args)
                ]
        if self.code in "AB":
            for r in rows:
                r.pop("embedding", None)
            context = "\n".join(map(render, rows[:10]))
            result = dict(
                context=context,
                tokens=tokens(context),
                candidates=rows,
                selected=rows[:10],
            )
        else:
            result = select(
                rows,
                np.asarray(self.enc.embed_query(q), dtype="<f4"),
                10,
                -1,
                100000,
                dedup=False,
            )
            for r in rows:
                r.pop("embedding")
        return dict(
            active=rows,
            query=str([q]) if self.code in "AB" else q,
            ms=(time.perf_counter() - start) * 1000,
            **result,
        )


def request(case):
    """Strip all gold labels and write inputs from a reader request."""
    return {
        **case["query"],
        "user_id": case["user_id"],
        "project_id": case["project_id"],
        "case_id": case["case_id"],
    }


def worker(folder, role):
    # The reader only receives queries, never values or expected answers.
    """Run a writer or reader in a fresh Python process."""
    enc = MiniLM()
    tokens("warm")
    requests = json.loads((folder / role).read_text(encoding="utf8"))
    with (folder / (role + ".jsonl")).open("w", encoding="utf8") as out:
        for item in requests:
            for code in "ABCDEF":
                arm = Arm(folder, code, item["case_id"], enc)
                row = dict(case_id=item["case_id"], arm=code, pid=os.getpid())
                if role == "writer":
                    row.update(actions=arm.put(item))
                else:
                    row.update(arm.query(item))
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
    if role == "writer":
        os._exit(0)


def run():
    """Collect six conditions for each frozen case."""
    enc = MiniLM()
    tokens("warm")
    data = cases()
    rest = [x for x in data if x["restart"]]
    with (
        tempfile.TemporaryDirectory(dir=".local") as folder,
        (OUT / "arms.jsonl").open("w", encoding="utf8") as out,
    ):
        root = Path(folder)
        for role, items in [("writer", rest), ("reader", [request(x) for x in rest])]:
            (root / role).write_text(json.dumps(items), encoding="utf8")
            subprocess.run(
                [sys.executable, "-X", "utf8", "-m", "phase2.bench", folder, role],
                check=True,
            )
        for w, r in zip(
            *(
                map(
                    json.loads,
                    (root / (role + ".jsonl")).read_text(encoding="utf8").splitlines(),
                )
                for role in ("writer", "reader")
            ),
            strict=True,
        ):
            assert (w["case_id"], w["arm"]) == (r["case_id"], r["arm"]) and w[
                "pid"
            ] != r["pid"]
            print(
                json.dumps(
                    dict(writer=w["pid"], actions=w["actions"], **r), ensure_ascii=False
                ),
                file=out,
            )
        for case in data:
            if case["restart"]:
                continue
            for code in "ABCDEF":
                arm = Arm(folder, code, case["case_id"], enc)
                actions = arm.put(case)
                result = arm.query(request(case))
                print(
                    json.dumps(
                        dict(
                            case_id=case["case_id"], arm=code, actions=actions, **result
                        ),
                        ensure_ascii=False,
                    ),
                    file=out,
                )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(Path(sys.argv[1]), sys.argv[2])
    else:
        run()
