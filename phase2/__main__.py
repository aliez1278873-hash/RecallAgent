"""Interactive RecallAgent. Only the trusted local operator switches scope."""
# ruff: noqa: T201  # Console output is the CLI interface.

import asyncio
import json
import sys
from pathlib import Path

from memory_agent.utils import load_chat_model
from phase1.local import server

from .agent import ask
from .encoder import MiniLM
from .store import Scope, Store


def show(value):
    """Print a human-readable trace."""
    print(json.dumps(value, ensure_ascii=False, indent=2))


async def main():
    """Run a private local session until the operator exits."""
    model = load_chat_model("openai/recall-local")
    db = Store(Path(".local/recall.sqlite"), MiniLM())
    s = Scope("alice", "Alpha", "1")
    print(
        "/switch USER PROJECT THREAD | /active | /versions | /thread | /global | /reindex | /exit\n"
        "/fact TYPE ADD|UPDATE|DELETE ENTITY ATTRIBUTE [VALUE] | /pref ADD|UPDATE|DELETE ENTITY ATTRIBUTE [VALUE]"
    )
    print(
        "Remember my backend framework is Flask. | Update my backend framework to FastAPI."
    )
    while True:
        try:
            q = input(f"{s.user}/{s.project}/{s.thread}> ").strip()
            if not q:
                continue
            if q == "/exit":
                return
            if q.startswith("/switch "):
                s = Scope(*q.split()[1:])
            elif q in {"/active", "/versions", "/global"}:
                show(db.rows(s, history=q == "/versions", global_pref=q == "/global"))
            elif q == "/thread":
                show(db.thread(s)[1])
            elif q.startswith(("/pref ", "/fact ")):
                personal = q.startswith("/pref ")
                fields = q.split(maxsplit=4 if personal else 5)[1:]
                kind = "preference" if personal else fields.pop(0)
                op, entity, attribute, *rest = fields
                if op == "DELETE" and rest:
                    raise ValueError("Delete by entity and attribute only")
                show(
                    db.change(
                        s, op, entity, attribute, *rest, kind=kind, global_pref=personal
                    )
                )
            elif q == "/reindex":
                show(db.reindex(s))
                show(db.reindex(s, global_pref=True))
            elif q.startswith("/"):
                print("Unknown command")
            else:
                show(await ask(db, s, q, model))
        except EOFError:
            return
        except (ValueError, TypeError, LookupError) as e:
            print(str(e))


async def migration():
    """Replay the four Chinese migration turns in a clean database."""
    import tempfile

    with (
        tempfile.TemporaryDirectory(dir=".local") as tmp,
        open("phase2/results/migration.jsonl", "w", encoding="utf8") as f,
    ):
        db = Store(Path(tmp) / "demo", MiniLM())
        model = load_chat_model("openai/recall-local")
        for i, q in enumerate(
            [
                "我的后端项目使用 Flask。",
                "我的后端项目已经从 Flask 迁移到了 FastAPI。",
                "我目前的项目使用什么后端框架？",
                "我以前使用过什么框架？",
            ]
        ):
            s = Scope("demo", "Alpha", str(i))
            r = await ask(db, s, q, model)
            print(
                json.dumps(
                    dict(**r, versions=db.rows(s, history=True)), ensure_ascii=False
                ),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    with server():
        asyncio.run(migration() if sys.argv[1:] == ["migration"] else main())
