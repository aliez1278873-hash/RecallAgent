"""Fault injection and end-to-end local SQLite regressions."""

import asyncio
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage

from phase1.lab import ScriptedModel
from phase2.encoder import MiniLM
from phase3.agent import ask
from phase3.guard import authorize, execute, parse
from phase3.reproduce import FAULTS
from phase3.search import search, temporal
from phase3.store import Scope, Store

A = Scope("alice", "Project", "shared")
B = replace(A, user="bob")
C = replace(A, project="Else")
KEY = ("backend", "framework")


@pytest.fixture(scope="session")
def encoder():
    return MiniLM()


@pytest.fixture
def db(tmp_path, encoder):
    return Store(tmp_path / "facts.db", encoder)


def chain(db, s=A, values=("Flask", "FastAPI", "Django", "Spring Boot")):
    for i, x in enumerate(values):
        db.change(s, "UPDATE" if i else "ADD", *KEY, x)


def tool(op, v, key=KEY, **extra):
    return AIMessage(
        content="",
        tool_calls=[
            dict(
                name="Change",
                id="call",
                args=dict(
                    operation=op, value=v, entity=key[0], attribute=key[1], **extra
                ),
            )
        ],
    )


def run(db, q, msg, s=A):
    return asyncio.run(ask(db, s, q, ScriptedModel(msg, msg)))


@pytest.mark.parametrize(
    "q,op,bad",
    FAULTS
    + [
        ("Remember my backend framework is Django or Flask.", "ADD", "Flask"),
        ("Remember my backend framework is not Rails.", "ADD", "Rails"),
        ("Update my backend framework from Flask to FastAPI.", "UPDATE", "Flask"),
        ("Update my backend framework from FastAPI to Flask.", "UPDATE", "Flask"),
        ("Remember my backend framework is Koa?", "ADD", "Koa"),
        ("我计划下个月从 Django 迁移到 FastAPI。", "UPDATE", "FastAPI"),
        ("我还没有决定是否采用 PostgreSQL。", "ADD", "PostgreSQL"),
        ("别记住刚才提到的 Redis。", "ADD", "Redis"),
        ("Remember my backend framework is Flask and Django.", "ADD", "Django"),
        ("My editor is VS Code, not Visual Studio.", "ADD", "Visual Studio"),
    ],
)
def test_unsafe_call_does_not_change_database(db, q, op, bad):
    if op == "UPDATE":
        chain(db, values=["Flask"])
    before = db.rows(A, history=True)
    row = run(db, q, tool(op, bad, ("editor", "name") if "editor" in q else KEY))
    assert row["answer"] in ("HOLD", "CLARIFY", "FAILED", "UNKNOWN")
    assert before == db.rows(A, history=True)


@pytest.mark.parametrize(
    "key,extra",
    [
        (("framework", "backend"), {}),
        (("backend", "other"), {}),
        (KEY, {"user_id": "bob"}),
        (KEY, {"project_id": "Else"}),
        (KEY, {"memory_id": "pretend"}),
    ],
)
def test_key_and_identity(db, key, extra):
    assert (
        run(
            db,
            "Remember my backend framework is Flask.",
            tool("ADD", "Flask", key, **extra),
        )["answer"]
        == "FAILED"
    )
    assert not db.rows(A)


def test_valid_complex_and_retry(db):
    q = "Remember my backend framework is FastAPI, not Flask."
    response = asyncio.run(
        ask(db, A, q, ScriptedModel(tool("ADD", "Flask"), tool("ADD", "FastAPI")))
    )
    assert len(response["attempts"]) == 2 and response["answer"] == "ADD"
    assert (
        run(
            db,
            "Update my backend framework from FastAPI to Spring Boot.",
            tool("UPDATE", "Spring Boot"),
        )["answer"]
        == "UPDATE"
    )
    assert (
        run(
            db,
            "My editor is VS Code, not Visual Studio.",
            tool("ADD", "VS Code", ("editor", "name")),
        )["answer"]
        == "ADD"
    )
    assert (
        run(db, "我用的是 FastAPI，不是 Flask。", tool("ADD", "FastAPI"), B)["answer"]
        == "CLARIFY"
    )


def test_chinese_correction(db):
    db.change(A, "ADD", "后端", "框架", "Flask")
    assert (
        run(
            db,
            "请把我的后端框架从 Flask 更新成 FastAPI。",
            tool("UPDATE", "FastAPI", ("后端", "框架")),
        )["answer"]
        == "UPDATE"
    )
    assert (
        run(
            db,
            "我以前使用 FastAPI，现在已经换成 Django。",
            tool("UPDATE", "Django", ("后端", "框架")),
        )["answer"]
        == "UPDATE"
    )
    assert db.rows(A)[0]["content"] == "Django"


@pytest.mark.parametrize(
    "q,tag,values",
    [
        ("我现在使用什么框架？", "CURRENT", ["Spring Boot"]),
        ("我上一个框架是什么？", "PREVIOUS", ["Django"]),
        ("我最开始使用什么框架？", "EARLIEST", ["Flask"]),
        (
            "我的框架经历过哪些变化？",
            "HISTORY",
            ["Flask", "FastAPI", "Django", "Spring Boot"],
        ),
        ("之前使用 FastAPI，现在是什么？", "CURRENT", ["Spring Boot"]),
        ("现在和之前使用的框架有什么区别？", "COMPARE", ["Django", "Spring Boot"]),
        ("What was my previous backend framework?", "PREVIOUS", ["Django"]),
        ("Which framework in 2018?", "AMBIGUOUS", []),
    ],
)
def test_temporal(db, q, tag, values):
    chain(db)
    result = search(db, A, q)
    assert temporal(q) == tag
    assert [r["content"] for r in result["selected"]] == values


def test_reviewer_mixed_and_previous(db):
    chain(db, values=["Flask", "FastAPI"])
    q = "我之前用的是 Flask，现在用的是什么框架？"
    result = run(db, q, AIMessage(content="FastAPI"))
    assert (
        result["answer"] == "FastAPI" and "Flask" not in result["retrieval"]["context"]
    )
    db.change(A, "UPDATE", *KEY, "Django")
    assert (
        search(db, A, "What was my previous backend framework?")["selected"][0][
            "content"
        ]
        == "FastAPI"
    )


def test_scoped_dialogue(db):
    chain(db, values=["Flask"])
    other = replace(A, thread="other")
    db.change(other, "ADD", "editor", "name", "Vim")
    for user in (B, C):
        chain(db, user, ["Flask"])
    for s, q, v in [
        (A, "backend framework?", "Flask"),
        (other, "editor name?", "Vim"),
        (B, "framework?", "Flask"),
        (C, "framework?", "Flask"),
    ]:
        run(db, q, AIMessage(content=v), s)
    old = db.session(A)[0]
    db.change(A, "UPDATE", *KEY, "FastAPI")
    assert db.transcript(A)[0]["stale"] == 1 and not db.thread(A)[1]
    assert db.thread(other)[1] and db.thread(B)[1] and db.thread(C)[1]
    assert not db.remember_turn(A, old, "late", "Flask")
    db.change(A, "DELETE", *KEY)
    assert not db.transcript(A) and db.thread(other)[1] and db.thread(C)[1]
    assert "Flask" not in search(db, A, "Previous framework?")["context"]


def test_stale_resurrection_and_rollback(db):
    chain(db)
    ticket = db.session(A)[0]
    grant, prior = authorize(db, A, parse("Update my backend framework to Koa."))
    db.change(A, "DELETE", *KEY)
    with pytest.raises(ValueError):
        execute(db, A, grant, prior, tool("UPDATE", "Koa").tool_calls[0], ticket)
    with pytest.raises(ValueError):
        db.change(A, "ADD", *KEY, "Koa", ticket=ticket)
    assert not db.rows(A, history=True)
    chain(db, values=["Sanic"])
    with db.db() as c:
        c.execute(
            "CREATE TRIGGER stop BEFORE INSERT ON facts BEGIN SELECT RAISE(ABORT,'stop'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        db.change(A, "UPDATE", *KEY, "Koa")
    assert db.rows(A)[0]["content"] == "Sanic"


def test_restart_crash_concurrency(db):
    with ThreadPoolExecutor(4) as pool:
        ops = list(
            pool.map(lambda _: db.change(A, "ADD", *KEY, "Flask")["op"], range(6))
        )
    assert ops.count("ADD") == 1 and ops.count("NOOP") == 5
    db.change(A, "UPDATE", *KEY, "FastAPI", expected_version=1)
    with pytest.raises(ValueError):
        db.change(A, "UPDATE", *KEY, "Gin", expected_version=1)
    code = """import sqlite3,os,sys
c=sqlite3.connect(sys.argv[1])
c.execute("BEGIN IMMEDIATE")
c.execute("DELETE FROM facts")
os._exit(21)
"""
    assert subprocess.run([sys.executable, "-c", code, str(db.path)]).returncode == 21
    assert Store(db.path, db.encoder).rows(A)[0]["content"] == "FastAPI"


def test_followup_and_missing_reason(db):
    chain(db)
    run(db, "Which backend framework?", AIMessage(content="Spring Boot"))
    result = run(db, "它之前用的是什么？", AIMessage(content="Django"))
    assert result["answer"] == "Django" and result["retrieval"]["anchor"] == KEY
    assert (
        run(db, "为什么后来改成这个？", AIMessage(content="speed"))["answer"]
        == "UNKNOWN"
    )
    assert (
        run(db, "另外一个项目呢？", AIMessage(content="Rails"))["answer"] == "CLARIFY"
    )
    assert not db.session(C)[1]


def test_full_phrase_only_and_guarded_question(db):
    assert parse("我的后端框架使用什么").op == "READ"
    assert parse("我还没有决定是否采用 PostgreSQL。").op == "HOLD"
    assert (
        parse("Remember my backend framework is either Flask or Rails.").op == "CLARIFY"
    )
    assert parse("我计划下个月从 Django 迁移到 FastAPI。").op == "HOLD"
    assert parse("Remember my backend framework is Flask, not Django.").value == "Flask"
    assert parse("My editor is VS Code, not Visual Studio.").value == "VS Code"
    assert parse("我用的是 FastAPI，不是 Flask。", [KEY]).value == "FastAPI"


def test_no_contamination_from_plans(db):
    chain(db, values=["Express"])
    db.change(A, "ADD", "backend", "proposed framework", "Koa", kind="plan")
    assert "Koa" not in search(db, A, "backend framework?")["context"]
    assert "Koa" in search(db, A, "planned backend framework?")["context"]


def test_unrelated_turn_retained_during_global_update(db):
    chain(db)
    run(db, "backend framework?", AIMessage(content="Spring Boot"))
    db.change(A, "ADD", "editor", "name", "Vim", global_pref=True, kind="preference")
    db.change(
        A, "UPDATE", "editor", "name", "Emacs", global_pref=True, kind="preference"
    )
    assert db.thread(A)[1]
    assert db.session(A)[1] == [KEY]


def test_superseded_content_cannot_escape_via_answer(db):
    chain(db)
    result = run(db, "Which backend framework?", AIMessage(content="Flask"))
    assert result["answer"] == "UNKNOWN"
    assert "Flask" not in result["attempts"][0]["system"]


def test_version_chain_too_large_is_not_truncated(db):
    chain(db)
    row = search(db, A, "framework history", budget=4)
    assert not row["context"] and all(
        x["reason"] == "budget" for x in row["candidates"]
    )


def test_direct_reference_cannot_cross_project(db):
    chain(db)
    r = db.rows(A)[0]
    with pytest.raises(LookupError):
        db.remember_turn(
            C, db.session(C)[0], "x", "y", [(r["memory_id"], r["version"])]
        )
    assert not db.thread(C)[1]


def test_stale_write_does_not_block_other_project(db):
    ticket = db.session(C)[0]
    chain(db)
    assert db.remember_turn(C, ticket, "other", "safe")
