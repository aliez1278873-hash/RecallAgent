"""Replay frozen tasks through the graph. Scripted mode never asserts model quality."""

import asyncio
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage

from memory_agent.utils import load_chat_model
from phase1.lab import ScriptedModel
from phase1.local import server

from .agent import Scope, ask
from .encoder import MiniLM
from .store import Store, norm

OUT = Path("phase2/results")


def cases():
    """Validate the frozen UTF-8 dataset after newline normalization."""
    data = Path("phase2/cases.jsonl").read_text(encoding="utf8")
    if (
        hashlib.sha256(data.encode()).hexdigest()
        != "894caf15d2ec9005313d93850dd5cfd22ba05b456cac3792e12c4e92563e011c"
    ):
        raise ValueError("frozen tasks changed")
    return [json.loads(x) for x in data.splitlines()]


def scope(t):
    """Get the trusted test identity independently of model arguments."""
    return Scope(t["user_id"], t["project_id"], t.get("thread_id", "initial"))


def seed(db, case):
    """Insert only the initial distractors and conflicting scopes."""
    for t in case["initial"]:
        db.change(scope(t), "ADD", t["entity"], t["attribute"], t["value"])


def triple(t):
    """Normalize the subject, property and value for grading."""
    return (
        norm(t["entity"]),
        norm(t["attribute"]),
        norm(t.get("content", t.get("value", ""))),
    )


def matches(t, r):
    """Require both a scoped identity match and exact normalized fact."""
    return all(t[k] == r[k] for k in ("user_id", "project_id")) and triple(t) == triple(
        r
    )


def script(t):
    """Emit controlled native calls without feeding answer labels into retrieval."""
    if "op" not in t:
        return ScriptedModel(AIMessage(content="fixture"))
    args = dict(
        entity=t["entity"],
        attribute=t["attribute"],
        value=t["value"] if t["op"] != "DELETE" else "",
        operation="ADD" if t["op"] == "NOOP" else t["op"],
    )
    msg = AIMessage(content="", tool_calls=[dict(name="Change", args=args, id="call")])
    return ScriptedModel(msg, msg)


async def replay(live):
    """Exercise the same agent graph with fixtures or local Qwen."""
    encoder = MiniLM()
    model = load_chat_model("openai/recall-local") if live else None
    with (
        tempfile.TemporaryDirectory(dir=".local") as temp,
        (OUT / ("live.jsonl" if live else "script.jsonl")).open(
            "w", encoding="utf8"
        ) as log,
    ):
        for case in cases():
            if live and not case["live"]:
                continue
            path = Path(temp) / case["case_id"]
            db = Store(path, encoder)
            seed(db, case)
            actions = []
            for t in case["turns"]:
                row = await ask(db, scope(t), t["text"], model or script(t))
                actions.append(
                    dict(expected=t["op"], ok=row["result"].get("op") == t["op"], **row)
                )
            q = case["query"]
            s = scope({**case, **q})
            if case["restart"]:
                db = Store(path, encoder)
            read = await ask(db, s, q["text"], model or script(q))
            rows = db.rows(s)
            relevant = [r for r in rows if triple(r)[:2] == triple(t)[:2]]
            final = sorted(map(triple, relevant)) == sorted(
                map(triple, case["expected_final"])
            )
            hit = any(
                matches(x, r)
                for x in case["expected_evidence"]
                for r in read["trace"]["selected"]
            )
            correct = norm(read["answer"]) == norm(case["answer"]) if live else None
            raw = (
                norm(read["attempts"][-1].get("content", "")) == norm(case["answer"])
                if live
                else None
            )
            print(
                json.dumps(
                    dict(
                        case_id=case["case_id"],
                        actions=actions,
                        read=read,
                        active=rows,
                        final=final,
                        hit=hit,
                        correct=correct,
                        raw_correct=raw,
                    ),
                    ensure_ascii=False,
                ),
                file=log,
                flush=True,
            )


if __name__ == "__main__":
    if sys.argv[1] == "live":
        with server():
            asyncio.run(replay(True))
    else:
        asyncio.run(replay(False))
