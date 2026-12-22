"""Raw upstream prompt comparisons, separate from the new agent."""

import asyncio
import json
import sys
from pathlib import Path

from langchain_core.messages import AIMessage

from phase1.lab import SYSTEM_PROMPT, Lab, ScriptedModel
from phase1.local import (
    BRIEF_PROMPT,
    CONTEXT_PROMPT,
    STRICT_PROMPT,
    TOOL_PROMPT,
    server,
)

OUT = Path("phase2/results")
OUT.mkdir(exist_ok=True)


async def baseline():
    """Capture the original graph's unindexed prompt and limit behavior."""
    m = ScriptedModel(*(AIMessage(content="ok") for _ in range(5)))
    lab = Lab(m)
    ns = ("memories", "alice")
    for i in range(1, 13):
        await lab.store.aput(
            ns, str(i), {"content": f"service {i} runs on port {7000 + i}"}
        )
    rows = []
    for i in (1, 6, 12):
        q = f"Which port for service {i}?"
        await lab.ask("alice", str(i), q)
        rows.append(
            dict(
                q=q,
                prompt=m.requests[-1][0]["content"],
                limits={
                    k: [r.key for r in await lab.store.asearch(ns, query=q, limit=k)]
                    for k in [3, 10, 12]
                },
            )
        )
    await lab.ask("alice", "noise", "Which food is best?")
    await lab.ask("alice", "noise", "What port for service 12?")
    rows.append(dict(mixed=str([x.content for x in m.requests[-1][-3:]])))
    (OUT / "baseline.json").write_text(json.dumps(rows, indent=2), encoding="utf8")


async def compare():
    """Record independent upstream save, change and recall experiments."""
    for rep in range(int(sys.argv[2])):
        for name, p in zip(
            ["original", "brief", "strict", "tool", "context"],
            [SYSTEM_PROMPT, BRIEF_PROMPT, STRICT_PROMPT, TOOL_PROMPT, CONTEXT_PROMPT],
        ):
            lab = Lab(None, p)
            for i, text in enumerate(
                [
                    "Please remember my backend framework is Flask. Save this using upsert_memory.",
                    "My backend framework has changed from Flask to FastAPI. Please update the saved memory using upsert_memory.",
                    "What is my current backend framework? Give only its name.",
                ]
            ):
                before = [m.key for m in await lab.store.asearch(("memories", "u"))]
                try:
                    row = await lab.ask("u", str(i), text)
                except Exception as e:
                    row = {
                        "error": str(e),
                        "memories": {
                            m.key: m.value
                            for m in await lab.store.asearch(("memories", "u"))
                        },
                    }
                with (OUT / "prompts.jsonl").open("a", encoding="utf8") as f:
                    print(
                        json.dumps(
                            dict(rep=rep, prompt=name, stage=i, before=before, **row),
                            ensure_ascii=False,
                        ),
                        file=f,
                    )


if __name__ == "__main__":
    if sys.argv[1] == "baseline":
        asyncio.run(baseline())
    else:
        (OUT / "prompts.jsonl").write_text("")
        with server():
            asyncio.run(compare())
