"""Replay six retrieval arms and feature ablations without model decisions."""

import gzip
import random
import re
import sys
import time

from langgraph.store.memory import InMemoryStore

from phase2.encoder import MiniLM, tokens
from phase2.retrieval import retrieve as original
from phase2.store import Scope, render

from .runs import emit, frozen, run
from .search import POLICIES, search
from .store import Store
from .trials import prepare

ARMS = ["A", "B", *POLICIES]


def memory_store(db, scopes):
    """Use original unindexed Store with user-only scope and known IDs for updates."""
    mem = InMemoryStore()
    for s in scopes:
        for r in db.rows(s, history=True):
            mem.put(("memories", s.user), r["memory_id"], r)
    return mem


def lookup(db, mem, s, q, arm, previous, focus):
    """Keep timing around candidate retrieval and packing only."""
    if arm == "A":
        start = time.perf_counter()
        query = str([*previous, q])
        selected = [
            r.value.copy()
            for r in mem.search(("memories", s.user), query=query, limit=10)
        ]
        text = "\n".join(map(render, selected))
        return dict(
            query=query,
            context=text,
            tokens=tokens(text),
            selected=selected,
            candidates=selected,
            ms=1000 * (time.perf_counter() - start),
        )
    if arm == "B":
        old = bool(
            re.search(
                r"\b(previous|previously|formerly|before|old)\b|以前|之前|原来|过去",
                q,
                re.I,
            )
        )
        return original(db, s, q, previous=previous, history=old)
    return search(
        db,
        s,
        q,
        focus=focus,
        policy=POLICIES[arm],
        limit=1 if arm == "fixed_one" else 3,
    )


def identity(r):
    """Include the owner and version in every evidence reference."""
    return [
        r[x]
        for x in (
            "user_id",
            "project_id",
            "entity",
            "attribute",
            "content",
            "version",
            "status",
        )
    ]


def record(log, trace, **meta):
    """Keep a compact score matrix and full context, omitting vector payloads."""
    matrix = []
    for r in trace["candidates"]:
        matrix.append(
            [
                *identity(r),
                r.get("cosine", r.get("score")),
                r.get("entity_score"),
                r.get("attribute_score"),
                r.get("keyword"),
                r.get("distance"),
                r.get("rank_score", r.get("score")),
                r.get("reason", "selected"),
            ]
        )
    emit(
        log,
        **meta,
        query=trace["query"],
        relation=trace.get("time", "PREVIOUS" if trace.get("history") else "CURRENT"),
        context=trace["context"],
        tokens=trace["tokens"],
        ms=trace["ms"],
        selected=list(map(identity, trace["selected"])),
        matrix=matrix,
    )


def formal(tmp, enc, log):
    """Use identical intended data for all arms; omit answer labels from retrieval."""
    for c in frozen("accept.jsonl"):
        db = Store(tmp / c["id"], enc)
        prepare(db, c["initial"])
        s = Scope(c["user"], c["project"], "read")
        scopes = [s, Scope("iris", "Vega", "read"), Scope("leo", "Orion", "read")]
        for i, t in enumerate(c["writes"]):
            if "key" in t:
                db.change(
                    Scope(s.user, s.project, f"write{i}"),
                    t["op"],
                    *t["key"],
                    t["value"],
                )
        mem = memory_store(db, scopes)
        for arm in ARMS:
            previous = ()
            focus = []
            for i, q in enumerate(c["reads"]):
                row = lookup(db, mem, s, q["q"], arm, previous, focus)
                record(
                    log,
                    row,
                    id=c["id"],
                    arm=arm,
                    i=i,
                    question=q["q"],
                    expected=q["evidence"],
                    time=q["time"],
                    user=s.user,
                    project=s.project,
                )
                previous = (q["q"], "fixture")
                focus = sorted({(r["entity"], r["attribute"]) for r in row["selected"]})


def density(tmp, enc, log):
    """Mix domains and independently shuffle insertion order for each run."""
    data = frozen("density.jsonl")
    protocol = frozen("protocol.json")
    s = Scope("iris", "Orion", "read")
    for count, n in protocol["targets"].items():
        size = int(count)
        targets = list(range(5)) + random.Random(13 + size).sample(
            range(5, size), n - 5
        )
        for order in protocol["seeds"]:
            db = Store(tmp / f"{size}-{order}", enc)
            indices = list(range(size))
            random.Random(order).shuffle(indices)
            for idx in indices:
                e, a, v, q, *history = data[idx]
                if history:
                    db.change(s, "ADD", e, a, history[0])
                kind = "preference" if "偏好" in a else "fact"
                db.change(s, "UPDATE" if history else "ADD", e, a, v, kind=kind)
            mem = memory_store(db, [s])
            for idx in targets:
                e, a, v, q, *_ = data[idx]
                arms = ARMS.copy()
                random.Random(order * 1000 + idx).shuffle(arms)
                for arm in arms:
                    row = lookup(db, mem, s, q, arm, (), [])
                    record(
                        log,
                        row,
                        id=f"{size}-{order}-{idx}",
                        size=size,
                        seed=order,
                        i=idx,
                        arm=arm,
                        question=q,
                        expected=[[e, a, v]],
                        time="CURRENT",
                        user=s.user,
                        project=s.project,
                    )


if __name__ == "__main__":
    with (
        run() as (out, tmp),
        gzip.open(
            out / "scores.jsonl.gz", "xt", encoding="utf8", compresslevel=3
        ) as log,
    ):
        enc = MiniLM()
        tokens("warm")
        (density if sys.argv[1] == "density" else formal)(tmp, enc, log)
