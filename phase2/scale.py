"""Independent capacity probes and query construction experiments."""

import json
import tempfile
from pathlib import Path

import numpy as np
from langgraph.store.memory import InMemoryStore

from .retrieval import retrieve
from .store import Scope
from .tasks import OUT, MiniLM, Store


def run():
    """Measure real indexed search, scaling, query variants and calibration."""
    enc = MiniLM()
    dev = json.loads(Path("phase2/dev.json").read_text(encoding="utf8"))
    calibration = [
        dict(pair=[x, y], score=float(np.dot(enc.embed_query(x), enc.embed_query(y))))
        for x, y in dev
    ]
    (OUT / "calibration.json").write_text(
        json.dumps(calibration, ensure_ascii=False), encoding="utf8"
    )
    s = Scope("alice", "Alpha", "reader")
    indexed = InMemoryStore(index={"dims": 384, "embed": enc, "fields": ["content"]})
    ns = ("memories", s.user)
    for i in range(1, 13):
        indexed.put(ns, str(i), dict(content=f"service {i} runs on port {7000 + i}"))
    samples = []
    for i in (1, 6, 12):
        q = f"Which port for service {i}?"
        samples.append(
            dict(
                query=q,
                result=[
                    (item.key, item.score)
                    for item in indexed.search(ns, query=str([q]), limit=10)
                ],
            )
        )
    (OUT / "indexed.json").write_text(json.dumps(samples, indent=2), encoding="utf8")
    with (
        tempfile.TemporaryDirectory(dir=".local") as tmp,
        (OUT / "scale.jsonl").open("w", encoding="utf8") as log,
    ):
        db = Store(Path(tmp) / "scale", enc)
        for i in range(1, 501):
            db.change(s, "ADD", f"service {i}", "runs on port", str(7000 + i))
            if i not in (12, 50, 100, 500):
                continue
            for target in (1, i // 2, i, None):
                q = (
                    f"Which port for service {target}?"
                    if target
                    else "What is my favorite food?"
                )
                for k in (1, 3, 10):
                    runs = [retrieve(db, s, q, k=k) for _ in range(3)]
                    row = runs[0]
                    # Retain full score/order, compact the repeated candidate metadata.
                    print(
                        json.dumps(
                            dict(
                                size=i,
                                target=target,
                                k=k,
                                q=q,
                                ms=[r["ms"] for r in runs],
                                tokens=row["tokens"],
                                context=row["context"],
                                selected=[r["entity"] for r in row["selected"]],
                                scores=[
                                    [r["entity"], round(r["score"], 6), r["reason"]]
                                    for r in row["candidates"]
                                ],
                            )
                        ),
                        file=log,
                    )
        for entity, attribute, value in [
            ("frontend", "framework", "Svelte"),
            ("backend", "framework", "Flask"),
            ("music", "genre", "rock"),
            ("user", "favorite food", "pizza"),
        ]:
            db.change(s, "ADD", entity, attribute, value)
        with (OUT / "query.jsonl").open("w", encoding="utf8") as f:
            for q, prev, target in [
                (
                    "Which backend framework?",
                    ["My favorite food is pizza", "pizza pizza food"],
                    "backend",
                ),
                (
                    "Which framework does it use?",
                    ["Tell me about the frontend", "It is a web app."],
                    "frontend",
                ),
                (
                    "What is my favorite food?",
                    ["service 500 port", "Stored memory for service 500"],
                    "user",
                ),
                ("后端框架是什么？", ["前端用什么框架？", "Svelte"], "backend"),
            ]:
                for mode in "ABCD":
                    r = retrieve(db, s, q, previous=prev, mode=mode)
                    print(
                        json.dumps(
                            dict(
                                q=q,
                                prev=prev,
                                mode=mode,
                                query=r["query"],
                                target=target,
                                context=r["context"],
                                tokens=r["tokens"],
                                ms=r["ms"],
                                top=[(x["entity"], x["score"]) for x in r["selected"]],
                            ),
                            ensure_ascii=False,
                        ),
                        file=f,
                    )


if __name__ == "__main__":
    run()
