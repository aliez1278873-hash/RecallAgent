"""Exercise the upstream graph locally with a scripted or loopback model."""

import asyncio
import json
import os
import re
from collections import deque
from contextlib import nullcontext
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langsmith import tracing_context

from memory_agent import utils
from memory_agent.context import Context
from memory_agent.graph import builder
from memory_agent.prompts import SYSTEM_PROMPT


class ScriptedModel:
    """Replay explicit model messages. No model inference occurs."""

    def __init__(self, *responses):
        """Queue fixture responses in execution order."""
        self.responses = deque(responses)
        self.requests = []
        self.tools = []

    def bind_tools(self, tools):
        """Capture the functions the upstream graph exposes."""
        self.tools = tools
        return self

    async def ainvoke(self, messages):
        """Record what a model would receive and consume the next fixture."""
        self.requests.append(messages)
        return self.responses.popleft()


def action(content, *, key=None, call_id="call_1"):
    """Build an explicit test fixture for a memory tool call."""
    args = {"content": content, "context": "User explicitly requested this."}
    if key:
        args["memory_id"] = key
    return {"name": "upsert_memory", "args": args, "id": call_id}


class Lab:
    """Keep a single in-process store and separate user/thread checkpoints."""

    def __init__(self, model, prompt=SYSTEM_PROMPT):
        """Compile the original builder with fresh local storage."""
        self.model = model
        self.prompt = prompt
        self.store = InMemoryStore()
        self.graph = builder.compile(store=self.store, checkpointer=InMemorySaver())

    async def ask(self, user, session, text):
        """Run a turn and return observable node outputs and post-turn storage."""
        if not user.strip() or user == "default" or not session.strip():
            raise ValueError("Use explicit non-default user and session IDs")
        if self.model is None:
            base = os.getenv("OPENAI_API_BASE", "")
            if not (
                re.fullmatch(r"http://127\.0\.0\.1:\d+/v1", base)
                and base == os.getenv("OPENAI_BASE_URL")
                and os.getenv("OPENAI_API_KEY") == "local-only"
            ):
                raise RuntimeError("Start with python -m phase1.local")
        thread = json.dumps([user, session], ensure_ascii=False)
        config = {"configurable": {"thread_id": thread}, "recursion_limit": 8}
        ctx = Context(
            user_id=user, model="openai/recall-local", system_prompt=self.prompt
        )
        events = []
        # Only the scripted fixtures replace the model loader. Run them serially.
        with (
            tracing_context(enabled=False),
            patch.object(utils, "load_chat_model", return_value=self.model)
            if self.model is not None
            else nullcontext(),
        ):
            async for update in self.graph.astream(
                {"messages": [("user", text)]},
                config,
                context=ctx,
                stream_mode="updates",
            ):
                for node, delta in update.items():
                    for msg in delta["messages"]:
                        if isinstance(msg, AIMessage):
                            events.append(
                                dict(
                                    node=node,
                                    content=msg.content,
                                    calls=msg.tool_calls,
                                    usage=msg.usage_metadata,
                                )
                            )
                        else:
                            events.append(dict(node=node, **msg))
        records = await self.store.asearch(("memories", user), limit=100)
        return dict(
            user=user,
            session=session,
            input=text,
            events=events,
            memories={m.key: m.value for m in records},
        )


async def demo():
    """Run the deterministic scenario, including a same-key correction."""
    model = ScriptedModel(
        AIMessage(content="", tool_calls=[action("Use pytest")]),
        AIMessage(content="saved"),
        AIMessage(content="fixture"),
        AIMessage(content="fixture"),
    )
    lab = Lab(model)
    print("SCRIPTED MODEL | real graph, checkpoint and store | no inference")  # noqa: T201
    for user, session, text in [
        ("alice", "1", "Remember: use pytest"),
        ("alice", "2", "What do I use?"),
        ("bob", "2", "What do I use?"),
        ("alice", "3", "Change to unittest"),
    ]:
        if session == "3":
            old = await lab.store.asearch(("memories", user))
            model.responses.extend(
                [
                    AIMessage(
                        content="", tool_calls=[action("Use unittest", key=old[0].key)]
                    ),
                    AIMessage(content="updated"),
                ]
            )
        start = len(model.requests)
        row = await lab.ask(user, session, text)
        row["first_system_prompt"] = model.requests[start][0]["content"]
        print(json.dumps(row, indent=2))  # noqa: T201


if __name__ == "__main__":
    os.environ["SYSTEM_PROMPT"] = SYSTEM_PROMPT
    asyncio.run(demo())
