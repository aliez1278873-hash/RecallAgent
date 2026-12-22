"""Calibration and regression probes, separate from sealed acceptance data."""

import json

from phase2.encoder import MiniLM
from phase2.tasks import cases, scope, seed

from .runs import P, emit, run
from .search import POLICIES, search
from .store import Scope, Store


def main():
    """Evaluate sparse features on development and disclosed review cases only."""
    with run() as (out, tmp), (out / "dev.jsonl").open("x", encoding="utf8") as f:
        enc = MiniLM()
        base = [c for c in cases() if c["group"] in ("basic", "semantic")]
        shared = Store(tmp / "review", enc)
        seed(shared, base[0])
        probes = []
        for c in base:
            t = c["turns"][0]
            shared.change(scope(t), "ADD", t["entity"], t["attribute"], t["value"])
            probes.append((shared, scope(c), c["query"]["text"], c["answer"]))
        dev = Store(tmp / "dev", enc)
        s = Scope("dev", "project", "q")
        for e, a, v, q in json.loads((P / "dev.json").read_text(encoding="utf8")):
            dev.change(s, "ADD", e, a, v)
            probes.append((dev, s, q, v))
        for i, (db, user, q, value) in enumerate(probes):
            for policy, name in [(p, n) for n, p in POLICIES.items()]:
                trace = search(db, user, q, policy=policy)
                values = [r["content"] for r in trace["selected"]]
                rank = values.index(value) + 1 if value in values else 0
                emit(
                    f,
                    domain="review" if i < 16 else "dev",
                    name=name,
                    rank=rank,
                    extra=len(values) - int(bool(rank)),
                    target=value,
                    trace=trace,
                )


if __name__ == "__main__":
    main()
