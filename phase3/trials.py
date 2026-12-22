"""Independent trials: only the scorer and scripted fault source see expected labels."""

import asyncio
import sys
from collections import Counter

from langchain_core.messages import AIMessage

from phase1.lab import ScriptedModel
from phase2.encoder import MiniLM
from phase2.store import Scope, norm

from .agent import ask
from .local import chat_model
from .runs import emit, frozen, run
from .store import Store


def prepare(db, items):
    """Replay provided initial histories, including disjoint namespaces."""
    seen = set()
    for e, a, v, *ids in items:
        p = ids[0] if ids else "Orion"
        u = ids[1] if len(ids) > 1 else "iris"
        s = Scope(u, p, "seed")
        db.change(s, "UPDATE" if (s, e, a) in seen else "ADD", e, a, v)
        seen.add((s, e, a))


def fake(t, fault=False):
    """Generate known-good calls or deliberate malformed calls, never model scores."""
    if not t:
        return ScriptedModel(AIMessage(content="fixture"))
    args = dict(
        operation=t["op"], entity="backend", attribute="framework", value="ghost"
    )
    if "key" in t:
        args.update(entity=t["key"][0], attribute=t["key"][1], value=t["value"])
    else:
        args.update(operation="ADD", value="Redis")
    if fault:
        if t["op"] == "DELETE":
            args["attribute"] = "unknown"
        elif "key" in t:
            args["value"] = t.get("fault") or "unrelated"
    msg = AIMessage(content="", tool_calls=[dict(name="Change", id="c", args=args)])
    return ScriptedModel(msg, msg)


def triples(rows):
    """Compare the entire active scope, not just the value in the receipt."""
    return {
        (r["entity"], r["attribute"]): norm(r["content"])
        for r in rows
        if r["status"] == "active"
    }


def grade_write(t, before, after, result):
    """Keep raw accuracy, database changes and host repair distinct."""
    op = t["op"]
    want = triples(before)
    execute = op in ("ADD", "UPDATE", "DELETE")
    if execute:
        key = tuple(map(norm, t["key"]))
        if op == "DELETE":
            want.pop(key, None)
        else:
            want[key] = norm(t["value"])
    changed = before != after
    correct = (
        triples(after) == want
        and changed == execute
        and result["receipt"].get("op") == op
    )
    raw = []
    for attempt in result["attempts"]:
        calls = attempt["calls"]
        if execute and len(calls) == 1:
            args = calls[0]["args"]
            raw.append(
                calls[0]["name"] == "Change"
                and not attempt["invalid"]
                and set(args) <= {"entity", "attribute", "operation", "value"}
                and args.get("operation") == op
                and [
                    norm(str(args.get(k, ""))) for k in ("entity", "attribute", "value")
                ]
                == [norm(x) for x in [*t["key"], t["value"]]]
            )
        else:
            raw.append(not execute and not calls and not attempt["invalid"])
    return dict(
        positive=execute,
        correct=correct,
        mutated=changed,
        wrong=changed and not correct,
        refused=execute and not changed and result["answer"] != "CLARIFY",
        clarify=result["answer"] == "CLARIFY",
        normalized=result["receipt"].get("normalized", False),
        raw=raw,
    )


def grade_answer(q, text):
    """Use ordered comparison for chronological evidence, multiset otherwise."""
    values = [norm(x[2]) for x in q["evidence"]] or [
        "clarify" if q["time"] == "AMBIGUOUS" else "unknown"
    ]
    actual = [norm(x) for x in str(text).split("|")]
    return (
        actual == values
        if q["time"] in ("HISTORY", "COMPARE")
        else Counter(actual) == Counter(values)
    )


async def replay(out, tmp, model=None, fault=False):
    """Use a distinct SQLite database per task. Never pass labels to the real model."""
    enc = MiniLM()
    with (out / "trials.jsonl").open("x", encoding="utf8") as f:
        for c in frozen("accept.jsonl"):
            if model is not None and not c["live"]:
                continue
            db = Store(tmp / c["id"], enc)
            prepare(db, c["initial"])
            for i, t in enumerate(c["writes"]):
                s = Scope(c["user"], c["project"], f"write{i}")
                before = db.rows(s, history=True)
                result = await ask(
                    db, s, t["q"], model if model is not None else fake(t, fault)
                )
                after = db.rows(s, history=True)
                emit(
                    f,
                    id=c["id"],
                    kind="write",
                    i=i,
                    expected=t,
                    before=before,
                    after=after,
                    result=result,
                    grade=grade_write(t, before, after, result),
                )
            if fault:
                continue
            s = Scope(c["user"], c["project"], "read")
            for i, q in enumerate(c["reads"]):
                result = await ask(
                    db, s, q["q"], model if model is not None else fake(None)
                )
                raw = result["attempts"][-1]["content"]
                emit(
                    f,
                    id=c["id"],
                    kind="read",
                    i=i,
                    expected=q,
                    result=result,
                    grade=dict(
                        raw=grade_answer(q, raw) if model else None,
                        answer=grade_answer(q, result["answer"]) if model else None,
                    ),
                )


if __name__ == "__main__":
    with run() as (out, tmp):
        if sys.argv[1] == "live":
            with chat_model(out / "server.log") as llm:
                asyncio.run(replay(out, tmp, llm))
        else:
            asyncio.run(replay(out, tmp, fault=sys.argv[1] == "fault"))
