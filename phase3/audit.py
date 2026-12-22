"""Cross-check raw results against the frozen labels and exercise independent processes."""

import json
import os
import subprocess
import sys
from collections import Counter

from phase2.encoder import MiniLM, tokens
from phase2.store import Scope, render

from .runs import P, dump, frozen, run
from .search import search
from .store import Store
from .trials import grade_answer, grade_write


def check(folder, live=False):
    """Recompute scores, verify evidence packing and enumerate the actual denominators."""
    cases = {x["id"]: x for x in frozen("accept.jsonl")}
    counts = Counter()
    with (P / "runs" / folder / "trials.jsonl").open(encoding="utf8") as f:
        for line in f:
            event = json.loads(line)
            c = cases[event["id"]]
            kind = event["kind"]
            t = c[kind + "s"][event["i"]]
            assert event["expected"] == t
            result = event["result"]
            tr = result["retrieval"]
            assert tr["question"] == t["q"]
            assert json.loads(tr["scope"])[:2] == [c["user"], c["project"]]
            assert all(
                (row["user_id"], row["project_id"]) == (c["user"], c["project"])
                for row in tr["candidates"]
                + tr["selected"]
                + event.get("before", [])
                + event.get("after", [])
            )
            assert "\n".join(map(render, tr["selected"])) == tr["context"]
            assert tokens(tr["context"]) == tr["tokens"]
            last = result["attempts"][-1]
            if live:
                assert all(a.get("usage") for a in result["attempts"])
            if kind == "write":
                grade = grade_write(t, event["before"], event["after"], result)
                counts["mutations"] += int(grade["mutated"])
                if grade["positive"]:
                    counts["raw_first" if grade["raw"][0] else "raw_first_error"] += 1
                    outcome = "success" if grade["correct"] else "failed"
                    source = "normalized" if grade["normalized"] else "unmodified"
                    attempt = "first" if len(result["attempts"]) == 1 else "retry"
                    counts[f"{outcome}_{attempt}_{source}"] += 1
            else:
                counts["relations"] += 1
                counts["relation_match"] += int(t["time"] == tr["time"])
                if tr["context"]:
                    assert last["system"].endswith("\nRecords:\n" + tr["context"])
                grade = dict(
                    raw=grade_answer(t, last["content"]) if live else None,
                    answer=grade_answer(t, result["answer"]) if live else None,
                )
            assert grade == event["grade"]
            counts[kind] += 1
    return dict(counts)


def child(path, step):
    """Only the writer knows the generated value. Read from other sessions."""
    db = Store(path, MiniLM())
    s = Scope("probe", "Storage", step)
    if step == "writer":
        import uuid

        value = "db-" + uuid.uuid4().hex[:10]
        db.change(s, "ADD", "database", "engine", value)
        return value
    if step == "crash":
        with db.db(True) as c:
            c.execute("DELETE FROM facts")
            os._exit(21)
    if step == "delete":
        return db.change(s, "DELETE", "database", "engine")
    return search(db, s, "Which database engine do we use?")


def recovery(tmp):
    """Use the same database file in separate interpreters, no answer in argv."""
    records = {}
    for step in ("writer", "crash", "reader", "delete", "check"):
        proc = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "phase3.audit",
                "--child",
                str(tmp / "probe.sqlite"),
                step,
            ],
            capture_output=True,
            encoding="utf8",
            timeout=90,
        )
        assert proc.returncode == (21 if step == "crash" else 0), proc.stderr
        records[step] = dict(
            exit=proc.returncode, data=json.loads(proc.stdout) if proc.stdout else None
        )
    rows = records["reader"]["data"]["result"]["selected"]
    assert len(rows) == 1 and rows[0]["content"] == records["writer"]["data"]["result"]
    assert rows[0]["source_thread_id"] == "writer"
    assert records["check"]["data"]["result"]["candidates"] == []
    return records


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1] == "--child":
        print(json.dumps(dict(pid=os.getpid(), result=child(*sys.argv[2:]))))  # noqa: T201
    else:
        with run() as (out, tmp):
            script, fault, live = sys.argv[1:-1]
            dump(
                out / "check.json",
                dict(script=check(script), fault=check(fault), live=check(live, True)),
            )
            dump(out / "recovery.json", recovery(tmp))
