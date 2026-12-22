"""Extra development contrasts for field, alias and packing choices."""

from phase2.encoder import MiniLM

from .runs import emit, run
from .search import POLICIES, search
from .store import Scope, Store


def main():
    """Use a held-apart travel and library vocabulary."""
    with run() as (out, tmp), (out / "pairs.jsonl").open("x", encoding="utf8") as f:
        db = Store(tmp / "pairs", MiniLM())
        s = Scope("dev", "library", "one")
        keys = [
            "school",
            "library",
            "museum",
            "hotel",
            "park",
            "airport",
            "station",
            "theater",
            "cafe",
            "gym",
        ]
        attrs = ["address", "hours", "phone", "website", "contact"]
        values = ["West street", "8 AM", "555-0132", "example.test", "Sandra"]
        for i, k in enumerate(keys):
            for j, a in enumerate(attrs):
                db.change(s, "ADD", k, a, values[j])
        for i, k in enumerate(keys):
            for j, a in enumerate(attrs):
                q = [
                    "What is the address of the {}?",
                    "What are the opening hours for the {}?",
                    "Give me the {} phone number.",
                    "What is the {} website?",
                    "Who is the {} contact?",
                ][j].format(k)
                for name, p in POLICIES.items():
                    r = search(
                        db, s, q, policy=p, limit=1 if name == "fixed_one" else 3
                    )
                    found = [(x["entity"], x["attribute"]) for x in r["selected"]]
                    emit(
                        f,
                        q=q,
                        key=[k, a],
                        arm=name,
                        rank=found.index((k, a)) + 1 if (k, a) in found else 0,
                        returned=found,
                        ms=r["ms"],
                        tokens=r["tokens"],
                    )


if __name__ == "__main__":
    main()
