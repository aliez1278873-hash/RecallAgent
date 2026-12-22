"""Replay independent review cases against pristine phase two."""

import asyncio

from langchain_core.messages import AIMessage

from phase1.lab import ScriptedModel
from phase2.agent import ask
from phase2.encoder import MiniLM
from phase2.retrieval import retrieve
from phase2.store import Scope, Store
from phase2.tasks import cases, scope, script, seed

from .runs import dump, run

FAULTS = [
    ("Remember my backend framework is FastAPI.", "ADD", "API"),
    ("Remember my backend framework is Flask, not Django.", "ADD", "Django"),
    ("Update my backend framework to FastAPI.", "UPDATE", "API"),
]


async def main():
    """Record real tool receipts, database snapshots and ranked traces."""
    with run() as (out, tmp):
        enc = MiniLM()
        s = Scope("review", "Alpha", "one")
        editor = Scope("review", "Alpha", "two")
        rows = []
        for i, (q, op, bad) in enumerate(FAULTS):
            db = Store(tmp / f"fault{i}", enc)
            if i == 2:
                db.change(s, "ADD", "backend", "framework", "Flask")
            t = dict(op=op, entity="backend", attribute="framework", value=bad)
            row = await ask(db, s, q, script(t))
            rows.append(dict(question=q, run=row, after=db.rows(s, history=True)))
        db = Store(tmp / "time", enc)
        db.change(s, "ADD", "backend", "framework", "Flask")
        db.remember_turn(editor, 0, "Editor?", "Helix")
        before = db.thread(editor)
        db.change(s, "UPDATE", "backend", "framework", "FastAPI")
        q = "我之前用的是 Flask，现在用的是什么框架？"
        mixed = await ask(db, s, q, ScriptedModel(AIMessage(content="fixture")))
        db.change(s, "UPDATE", "backend", "framework", "Django")
        prior = await ask(
            db,
            s,
            "What was my previous backend framework?",
            ScriptedModel(AIMessage(content="fixture")),
        )
        dump(
            out / "faults.json",
            dict(
                writes=rows,
                mixed=mixed,
                previous=prior,
                editor_before=before,
                editor_after=db.thread(editor),
            ),
        )
        base = [c for c in cases() if c["group"] in ("basic", "semantic")]
        shared = Store(tmp / "shared", enc)
        seed(shared, base[0])
        separate = []
        for c in base:
            t = c["turns"][0]
            small = Store(tmp / c["case_id"], enc)
            seed(small, c)
            for db in (small, shared):
                db.change(scope(t), "ADD", t["entity"], t["attribute"], t["value"])
            separate.append(small)
        for label in ("single", "dense"):
            logs = []
            for c, small in zip(base, separate, strict=True):
                target = c["answer"]
                trace = retrieve(
                    small if label == "single" else shared, scope(c), c["query"]["text"]
                )
                values = [r["content"] for r in trace["selected"]]
                logs.append(
                    dict(
                        id=c["case_id"],
                        expected=target,
                        rank=values.index(target) + 1 if target in values else 0,
                        trace=trace,
                    )
                )
            dump(out / (label + ".json"), logs)
            print(  # noqa: T201
                label,
                sum(x["rank"] == 1 for x in logs),
                sum(bool(x["rank"]) for x in logs),
                sum(len(x["trace"]["selected"]) for x in logs),
                sum(x["trace"]["tokens"] for x in logs),
            )  # noqa: T201


if __name__ == "__main__":
    asyncio.run(main())
