"""Audit the raw submitted artifacts independently of prose and scores."""

import json

from phase2.report import load
from phase2.tasks import OUT, cases


def test_process_evidence():
    restart = [r for r in load("arms") if "writer" in r]
    assert len(restart) == 30
    for r in restart:
        assert r["writer"] != r["pid"]
        if r["arm"] == "A":
            assert not r["active"]
        else:
            assert len(r["active"]) == 3
            if r["arm"] == "F":
                assert all(x["source_thread_id"] != "read" for x in r["active"])


def test_frozen_set_and_traces():
    frozen = {c["case_id"]: c for c in cases()}
    assert len(frozen) == 50
    for mode in ("script", "live"):
        rows = load(mode)
        assert len(rows) == (50 if mode == "script" else 12)
        for r in rows:
            c = frozen[r["case_id"]]
            q = r["read"]
            assert c["query"]["text"] == q["trace"]["question"]
            assert q["trace"]["context"] in q["attempts"][0]["system"]
            assert q["trace"]["tokens"] <= 180
            for step in [*r["actions"], q]:
                assert 1 <= len(step["attempts"]) <= 2
                assert all(
                    (x["user_id"], x["project_id"]) == (c["user_id"], c["project_id"])
                    for x in step["trace"]["candidates"]
                )
            if mode == "script":
                assert r["correct"] is None and r["final"]


def test_twelve_items():
    raw = json.loads((OUT / "baseline.json").read_text(encoding="utf8"))
    for row in raw[:3]:
        assert row["limits"]["10"] == list(map(str, range(1, 11)))
        assert (
            "[12]:" not in row["prompt"]
            and row["prompt"].count("similarity: None") == 10
        )
    assert len(load("scale")) == 48
