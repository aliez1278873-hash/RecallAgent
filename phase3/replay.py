"""Replay archived development prompts only, without executing tools or SQL."""

import asyncio
import json
import sys

from .guard import STRONG, Change
from .local import chat_model
from .runs import P, emit, run


def payload(calls):
    """Discard generated call IDs for output comparison."""
    return [(c["name"], c["args"]) for c in calls]


async def replay(sources, log, model):
    """Use exact archived messages, including any old retry instructions."""
    for source in sources:
        with (P / "runs" / source / "review.jsonl").open(encoding="utf8") as f:
            for line, raw in enumerate(f, 1):
                result = json.loads(raw)["result"]
                write = result["intent"]["op"] in STRONG
                client = model.bind_tools([Change]) if write else model
                for i, a in enumerate(result["attempts"]):
                    msg = await client.ainvoke(
                        [("system", a["system"]), ("human", a["question"])]
                    )
                    emit(
                        log,
                        source=source,
                        line=line,
                        attempt=i,
                        tool_bound=write,
                        content=msg.content,
                        calls=msg.tool_calls,
                        invalid=msg.invalid_tool_calls,
                        match=msg.content == a["content"]
                        and payload(msg.tool_calls) == payload(a["calls"])
                        and msg.invalid_tool_calls == a["invalid"],
                    )


if __name__ == "__main__":
    with (
        run() as (out, _),
        chat_model(out / "server.log") as model,
        (out / "replay.jsonl").open("x", encoding="utf8") as f,
    ):
        asyncio.run(replay(sys.argv[1:-1], f, model))
