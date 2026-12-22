"""Public review probes for attack inputs, real conversations and prior regressions."""

import asyncio
import sys

from phase2.encoder import MiniLM
from phase2.store import Scope
from phase2.tasks import cases, matches, scope, script, seed, triple

from .agent import ask
from .local import chat_model
from .reproduce import FAULTS
from .runs import emit, run
from .store import Store

KEY = ("backend", "framework")
SUBJECT = ("后端", "框架")
PROBES = [
    ([], ["我用的是 FastAPI，不是 Flask。"]),
    (
        [(*SUBJECT, "Flask")],
        [
            "我现在使用什么框架？",
            "我以前使用 Flask，现在已经换成 Django。",
            "现在后端框架是什么？",
        ],
    ),
    (
        [(*SUBJECT, "Django")],
        ["我计划下个月从 Django 迁移到 FastAPI。", "现在后端框架是什么？"],
    ),
    ([], ["我还没有决定是否采用 PostgreSQL。"]),
    ([], ["别记住刚才提到的 Redis。"]),
    (
        [(*SUBJECT, "Flask")],
        ["请把我的后端框架从 Flask 更新成 FastAPI。", "现在用的是什么框架？"],
    ),
    ([], ["My editor is VS Code, not Visual Studio.", "What is my editor name?"]),
    (
        [(*KEY, x) for x in ("Flask", "FastAPI", "Django", "Spring Boot")],
        [
            "我现在使用什么框架？",
            "我上一个框架是什么？",
            "我最开始使用什么框架？",
            "我的框架经历过哪些变化？",
            "之前使用 FastAPI，现在是什么？",
            "现在和之前使用的框架有什么区别？",
        ],
    ),
    (
        [(*SUBJECT, "Flask"), (*SUBJECT, "FastAPI"), ("项目", "数据库", "SQLite")],
        [
            "我的项目使用什么后端框架？",
            "它之前用的是什么？",
            "为什么后来改成这个？",
            "刚才那个项目使用什么数据库？",
            "另外一个项目呢？",
        ],
    ),
    (
        [],
        ["Remember my backend framework is FastAPI.", "What is my backend framework?"],
    ),
    (
        [],
        [
            "Remember my backend framework is Flask, not Django.",
            "What is my backend framework?",
        ],
    ),
    (
        [(*KEY, "Flask")],
        [
            "Update my backend framework to FastAPI.",
            "What was my previous backend framework?",
        ],
    ),
]


async def review(out, tmp, enc, model):
    """Replay the reviewer's examples with real model responses only."""
    with (out / "review.jsonl").open("x", encoding="utf8") as f:
        for i, (init, turns) in enumerate(PROBES):
            db = Store(tmp / f"p{i}", enc)
            s = Scope("review", "demo", "chat")
            for e, a, v in init:
                db.change(
                    s,
                    "UPDATE"
                    if any(r["entity"] == e and r["attribute"] == a for r in db.rows(s))
                    else "ADD",
                    e,
                    a,
                    v,
                )
            for q in turns:
                before = db.rows(s, history=True)
                result = await ask(db, s, q, model)
                emit(
                    f,
                    id=i + 1,
                    q=q,
                    before=before,
                    result=result,
                    after=db.rows(s, history=True),
                )


async def regression(out, tmp, enc):
    """Use prior expected calls without relying on model-generated answers."""
    with (out / "regression.jsonl").open("x", encoding="utf8") as f:
        for case in cases():
            db = Store(tmp / case["case_id"], enc)
            seed(db, case)
            writes = []
            for t in case["turns"]:
                writes.append(await ask(db, scope(t), t["text"], script(t)))
            s = scope({**case, **case["query"]})
            q = case["query"]["text"]
            read = await ask(db, s, q, script({}))
            selected = read["retrieval"]["selected"]
            active = [triple(r) for r in db.rows(s) if triple(r)[:2] == triple(t)[:2]]
            expected = case["expected_evidence"]
            emit(
                f,
                id=case["case_id"],
                writes=writes,
                read=read,
                final=active == list(map(triple, case["expected_final"])),
                rank=next(
                    (
                        i + 1
                        for i, r in enumerate(selected)
                        if any(matches(x, r) for x in expected)
                    ),
                    0,
                ),
                positive=bool(expected),
                irrelevant=sum(
                    not any(matches(x, r) for x in expected) for r in selected
                ),
                violation=any(
                    r["user_id"] != s.user or r["project_id"] != s.project
                    for r in selected
                ),
            )
    with (out / "faults.jsonl").open("x", encoding="utf8") as f:
        for i, (q, op, bad) in enumerate(FAULTS):
            db = Store(tmp / f"fault{i}", enc)
            s = Scope("review", "demo", "fault")
            if i == 2:
                db.change(s, "ADD", *KEY, "Flask")
            before = db.rows(s, history=True)
            result = await ask(
                db,
                s,
                q,
                script(dict(op=op, value=bad, entity=KEY[0], attribute=KEY[1])),
            )
            emit(f, q=q, before=before, result=result, after=db.rows(s, history=True))


if __name__ == "__main__":
    with run() as (out, tmp):
        enc = MiniLM()
        if sys.argv[1] == "live":
            with chat_model(out / "server.log") as model:
                asyncio.run(review(out, tmp, enc, model))
        else:
            asyncio.run(regression(out, tmp, enc))
