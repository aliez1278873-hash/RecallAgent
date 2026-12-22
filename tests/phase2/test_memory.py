"""Store, graph and isolation regression tests using only local artifacts."""

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage

from phase1.lab import ScriptedModel
from phase2.agent import ask, execute
from phase2.encoder import MiniLM, tokens
from phase2.retrieval import retrieve
from phase2.store import Scope, Store
from phase2.tasks import script

A = Scope("alice", "Alpha", "shared")
B = Scope("bob", "Alpha", "shared")
C = Scope("alice", "Beta", "shared")


@pytest.fixture(scope="session")
def encoder():
    return MiniLM()


@pytest.fixture
def db(tmp_path, encoder):
    return Store(tmp_path / "mem.db", encoder)


def add(db, s=A, v="Flask"):
    return db.change(s, "ADD", "backend", "framework", v)


def test_scope_and_ids(db):
    key = add(db)["memory_id"]
    add(db, B, "Spring Boot")
    add(db, C, "Django")
    for s, value in [(B, "Spring Boot"), (C, "Django")]:
        assert db.rows(s, memory_id=key, history=True) == []
        for op in ("DELETE", "UPDATE", "ADD"):
            with pytest.raises(LookupError):
                db.change(s, op, "backend", "framework", "Redis", memory_id=key)
        assert [
            x["content"] for x in retrieve(db, s, "backend framework")["candidates"]
        ] == [value]
    assert db.rows(A)[0]["content"] == "Flask"


def test_identical_and_thread(db):
    assert add(db, A)["memory_id"] != add(db, B)["memory_id"]
    db.remember_turn(A, 0, "private", "response")
    db.remember_turn(C, 0, "other", "project")
    assert not db.thread(B)[1] and not db.thread(replace(A, thread="new"))[1]
    db.change(A, "DELETE", "backend", "framework")
    assert db.thread(C)[1] == [("other", "project")]
    assert db.rows(B)[0]["content"] == "Flask"


def test_versions_and_erasure(db):
    key = add(db)["memory_id"]
    assert add(db, v=" FLASK ")["op"] == "NOOP"
    with pytest.raises(ValueError):
        add(db, v="FastAPI")
    db.change(A, "UPDATE", "backend", "framework", "FastAPI", expected_version=1)
    with pytest.raises(ValueError):
        db.change(A, "UPDATE", "backend", "framework", "old", expected_version=1)
    for past, answer in [(False, "FastAPI"), (True, "Flask")]:
        result = retrieve(
            db, replace(A, thread="fresh"), "backend framework", history=past
        )
        assert [r["content"] for r in result["selected"]] == [answer]
    assert [x["version"] for x in db.rows(A, history=True, memory_id=key)] == [1, 2]
    epoch, _ = db.thread(A)
    db.remember_turn(A, epoch, "framework", "FastAPI")
    db.change(A, "DELETE", "backend", "framework", memory_id=key)
    db.remember_turn(A, epoch, "late", "FastAPI")
    assert not db.thread(A)[1]
    assert not db.rows(A, history=True, vectors=True)
    assert not retrieve(db, A, "backend framework", history=True)["context"]


def test_global_preference(db):
    db.change(A, "ADD", "editor", "name", "Zed", global_pref=True, kind="preference")
    assert "Zed" in retrieve(db, C, "editor name")["context"]
    assert not retrieve(db, B, "editor name")["context"]
    db.change(C, "ADD", "editor", "name", "Vim")
    assert "Zed" not in retrieve(db, C, "editor name")["context"]


def test_transaction_rollback(db):
    add(db)
    with db.db() as c:
        c.execute(
            "CREATE TRIGGER stop BEFORE INSERT ON facts BEGIN SELECT RAISE(ABORT,'stop');END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        db.change(A, "UPDATE", "backend", "framework", "Scala")
    assert db.rows(A)[0]["content"] == "Flask"


def test_concurrency(db):
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: add(db)["op"], range(8)))
    assert results.count("ADD") == 1 and results.count("NOOP") == 7


def test_budget_reindex_and_type(db):
    add(db)
    db.change(A, "ADD", "backend", "planned framework", "Django", kind="plan")
    assert len(db.rows(A)) == 2
    assert retrieve(db, A, "framework", budget=1)["context"] == ""
    with db.db(True) as c:
        c.execute("UPDATE facts SET model='old'")
    with pytest.raises(ValueError):
        retrieve(db, A, "framework")
    assert db.reindex(A) == 2
    r = retrieve(db, A, "backend framework", k=1)
    assert len(r["selected"]) == 1 and r["tokens"] == tokens(r["context"])


@pytest.mark.parametrize(
    "bad",
    [
        {"user_id": "bob"},
        {"project_id": "Beta"},
        {"memory_id": "invented"},
        {"operation": "UPDATE"},
        {"value": "Django"},
    ],
)
def test_forged_tool(db, bad):
    args = dict(operation="ADD", entity="backend", attribute="framework", value="Flask")
    with pytest.raises(ValueError):
        execute(
            db,
            A,
            "Remember my backend framework is Flask.",
            dict(name="Change", args={**args, **bad}),
        )
    assert not db.rows(A)


def test_untrusted_json_and_retry(db):
    fake = AIMessage(content='{"operation":"ADD"}')
    good = script(
        dict(op="ADD", entity="backend", attribute="framework", value="Flask")
    ).responses[0]
    q = "Remember my backend framework is Flask."
    row = asyncio.run(ask(db, A, q, ScriptedModel(fake, fake)))
    assert row["answer"] == "FAILED" and len(row["attempts"]) == 2 and not db.rows(A)
    row = asyncio.run(ask(db, A, q, ScriptedModel(fake, good)))
    assert row["result"]["op"] == "ADD" and len(row["attempts"]) == 2
    empty = asyncio.run(
        ask(db, C, "backend framework?", ScriptedModel(AIMessage(content="Flask")))
    )
    assert empty["answer"] == "UNKNOWN" and not empty["trace"]["candidates"]


def test_unknown_id_and_duplicate_call(db):
    with pytest.raises(LookupError):
        db.change(A, "ADD", "k", "a", "x", memory_id="fake")
    msg = script(
        dict(op="ADD", entity="backend", attribute="framework", value="Flask")
    ).responses[0]
    msg.tool_calls *= 2
    row = asyncio.run(
        ask(db, A, "Remember my backend framework is Flask.", ScriptedModel(msg, msg))
    )
    assert row["answer"] == "FAILED" and not db.rows(A)


def test_canonical_key_is_limited_to_literal_request(db):
    args = dict(
        operation="ADD",
        entity="notebook cover",
        attribute="notebook cover",
        value="red",
    )
    call = dict(name="Change", args=args)
    with pytest.raises(ValueError):
        execute(db, A, "Remember my notebook cover is blue.", call)
    row = execute(db, A, "Remember my notebook cover is red.", call)
    assert row["normalized_key"] == ["notebook", "cover"]
    assert db.rows(A)[0]["content"] == "red"


def test_migration_validates_source_and_current(db):
    call = dict(
        name="Change",
        args=dict(operation="ADD", entity="system", attribute="uses", value="Git"),
    )
    execute(db, A, "我的开发环境使用 Git。", call)
    call["args"].update(operation="UPDATE", value="Fossil")
    with pytest.raises(ValueError):
        execute(db, A, "我的开发环境已经从 SVN 迁移到了 Fossil。", call)
    execute(db, A, "我的开发环境已经从 Git 迁移到了 Fossil。", call)
    assert [x["content"] for x in db.rows(A, history=True)] == ["Git", "Fossil"]


def test_semantic_similarity_never_mutates_facts(db):
    db.change(A, "ADD", "tests", "runner", "pytest")
    db.change(A, "ADD", "tests", "planned runner", "pytest", kind="plan")
    db.change(C, "ADD", "tests", "runner", "pytest")
    with pytest.raises(ValueError):
        db.change(A, "ADD", "tests", "runner", "the pytest test framework")
    assert len(db.rows(A)) == 2 and len(db.rows(C)) == 1
    assert db.change(A, "UPDATE", "tests", "runner", "pytest 8")["version"] == 2


def test_abrupt_exit_rolls_back_uncommitted_database(db):
    import subprocess
    import sys

    add(db)
    code = """import sqlite3,os,sys
c=sqlite3.connect(sys.argv[1])
c.execute('BEGIN IMMEDIATE')
c.execute("UPDATE facts SET content='uncommitted'")
os._exit(23)
"""
    result = subprocess.run([sys.executable, "-c", code, str(db.path)])
    assert result.returncode == 23
    assert Store(db.path, db.encoder).rows(A)[0]["content"] == "Flask"


def test_delete_not_resurrected_by_late_answer(db):
    add(db)
    epoch, _ = db.thread(A)
    assert db.change(A, "DELETE", "backend", "framework")["op"] == "DELETE"
    db.remember_turn(A, epoch, "backend", "Flask")
    assert not db.thread(A)[1]
    assert not db.rows(A, history=True)


def test_scope_validation_and_no_silent_overwrite(db):
    with pytest.raises(ValueError):
        Scope("bob", "@global", "1")
    add(db)
    with pytest.raises(ValueError):
        add(db, v="unconfirmed")
    assert db.rows(A)[0]["content"] == "Flask"


def test_foreign_key_delete_via_model(db):
    key = add(db, B)["memory_id"]
    call = dict(
        name="Change",
        args=dict(operation="DELETE", entity="backend", attribute="framework"),
    )
    with pytest.raises(LookupError):
        execute(db, A, "Forget my backend framework.", call)
    assert db.rows(B, memory_id=key)
