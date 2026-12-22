"""Local-only Qwen3 and human-operated console."""

import asyncio
import json
from contextlib import contextmanager
from unittest.mock import patch

from memory_agent.utils import load_chat_model
from phase1 import local
from phase2.encoder import ROOT, MiniLM
from phase2.store import Scope

from .agent import ask
from .store import Store


@contextmanager
def chat_model(log):
    """Reuse the phase-one loopback server, routing only its log to the new run."""
    directory = local.LOCAL

    class Paths:
        def __truediv__(self, filename):
            return log if filename == "server.log" else directory / filename

    with patch.object(local, "LOCAL", Paths()), local.server():
        model = load_chat_model("openai/recall-local")
        yield model


async def console():
    """Start a persistent phase-three database separate from prior versions."""
    path = ROOT / ".local/phase3"
    path.mkdir(exist_ok=True)
    db = Store(path / "recall.sqlite", MiniLM())
    s = Scope("demo", "Alpha", "one")
    with chat_model(path / "console.log") as model:
        print("/switch USER PROJECT THREAD | /active | /versions | /thread | /exit")  # noqa: T201
        while True:
            try:
                q = input(f"{s.user}/{s.project}/{s.thread}> ").strip()
                if q == "/exit":
                    return
                if not q:
                    continue
                if q.startswith("/switch "):
                    s = Scope(*q.split()[1:])
                    continue
                if q in ("/active", "/versions"):
                    result = db.rows(s, history=q == "/versions")
                elif q == "/thread":
                    result = db.transcript(s)
                elif q.startswith("/"):
                    continue
                else:
                    result = await ask(db, s, q, model)
                print(json.dumps(result, ensure_ascii=False, indent=2))  # noqa: T201
            except EOFError:
                return
            except (TypeError, ValueError, LookupError) as e:
                print(str(e))  # noqa: T201


if __name__ == "__main__":
    asyncio.run(console())
