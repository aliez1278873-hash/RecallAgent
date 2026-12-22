from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.errors import GraphRecursionError
from langsmith import tracing_context

from memory_agent import tools, utils
from memory_agent.context import Context
from memory_agent.state import State
from phase1.lab import Lab, ScriptedModel, action

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def clean_prompt(monkeypatch):
    monkeypatch.delenv("SYSTEM_PROMPT", raising=False)


def done():
    return AIMessage(content="done")


def write(*actions):
    return AIMessage(content="", tool_calls=list(actions))


async def test_function_schema_and_tool_result():
    model = ScriptedModel(write(action("pytest")), done())
    row = await Lab(model).ask("a", "1", "remember")
    assert model.tools == [tools.upsert_memory]
    parameters = convert_to_openai_tool(model.tools[0])["function"]["parameters"]
    assert set(parameters["properties"]) == {"content", "context", "memory_id"}
    assert set(parameters["required"]) == {"content", "context"}
    assert [e["node"] for e in row["events"]] == [
        "call_model",
        "store_memory",
        "call_model",
    ]
    (key,) = row["memories"]
    UUID(key)
    system, human, ai, tool = model.requests[1]
    assert isinstance(human, HumanMessage) and isinstance(tool, ToolMessage)
    assert tool.tool_call_id == ai.tool_calls[0]["id"]
    assert tool.content == f"Stored memory {key}"
    assert key in system["content"]


async def test_direct_end():
    result = await Lab(ScriptedModel(done())).ask("a", "1", "hello")
    assert [e["node"] for e in result["events"]] == ["call_model"]
    assert not result["memories"]


async def test_state_reducer_and_checkpoint():
    model = ScriptedModel(done(), done(), done())
    lab = Lab(model)
    await lab.ask("a", "1", "one")
    await lab.ask("a", "1", "two")
    assert [m.content for m in model.requests[1][1:]] == ["one", "done", "two"]
    await lab.ask("a", "2", "three")
    assert [m.content for m in model.requests[2][1:]] == ["three"]


async def test_cross_thread_recall_and_user_isolation():
    model = ScriptedModel(write(action("Redis")), done(), done(), done())
    lab = Lab(model)
    await lab.ask("a", "1", "private-note")
    await lab.ask("a", "2", "check")
    assert len(model.requests[2]) == 2
    assert "Redis" in model.requests[2][0]["content"]
    other = await lab.ask("b", "1", "check")
    assert not other["memories"]
    assert len(model.requests[3]) == 2
    assert "<memories>" not in model.requests[3][0]["content"]


async def test_raw_shared_checkpoint_exposes_history_even_when_store_is_separate():
    # Negative control: deliberately bypass Lab.ask's composite thread key.
    model = ScriptedModel(done(), done())
    lab = Lab(model)
    with (
        tracing_context(enabled=False),
        patch.object(utils, "load_chat_model", return_value=model),
    ):
        for user, text in [("a", "private-note"), ("b", "check")]:
            await lab.graph.ainvoke(
                State(messages=[HumanMessage(content=text)]),
                {"configurable": {"thread_id": "shared"}},
                context=Context(user_id=user, model="local/phase1"),
            )
    assert model.requests[1][1].content == "private-note"
    assert "<memories>" not in model.requests[1][0]["content"]


async def test_update_requires_key_and_is_namespaced():
    model = ScriptedModel(write(action("old")), done())
    lab = Lab(model)
    (key,) = (await lab.ask("a", "1", "save"))["memories"]
    for user, value in [("b", "unrelated"), ("a", "new")]:
        model.responses.extend([write(action(value, key=key)), done()])
        row = await lab.ask(user, "2", "update")
        assert list(row["memories"]) == [key]
        assert row["memories"][key]["content"] == value
    assert (await lab.store.aget(("memories", "b"), key)).value[
        "content"
    ] == "unrelated"
    model.responses.extend([write(action("new")), done()])
    assert len((await lab.ask("a", "3", "repeat"))["memories"]) == 2


async def test_multiple_tool_calls_match_ids():
    model = ScriptedModel(write(action("x"), action("y", call_id="call_2")), done())
    row = await Lab(model).ask("a", "1", "two facts")
    assert {m["content"] for m in row["memories"].values()} == {"x", "y"}
    assert [m.tool_call_id for m in model.requests[-1][-2:]] == ["call_1", "call_2"]


async def test_last_three_messages_limit_ten_no_embedding():
    model = ScriptedModel(done(), done(), done())
    lab = Lab(model)
    for i in range(12):
        await lab.store.aput(("memories", "a"), str(i), {"content": f"fact-{i}"})
    with patch.object(
        type(lab.store), "asearch", AsyncMock(wraps=lab.store.asearch)
    ) as search:
        for msg in ["one", "two", "three"]:
            await lab.ask("a", "1", msg)
        # Lab.ask also reads a post-turn snapshot.
        search.assert_any_await(
            ("memories", "a"), query=str(["two", "done", "three"]), limit=10
        )
    assert model.requests[-1][0]["content"].count("(similarity: None)") == 10


async def test_fresh_runtime_loses_in_memory_data():
    await Lab(ScriptedModel(write(action("x")), done())).ask("a", "1", "save")
    model = ScriptedModel(done())
    row = await Lab(model).ask("a", "1", "check")
    assert not row["memories"] and len(model.requests[0]) == 2
    assert "<memories>" not in model.requests[0][0]["content"]


async def test_loop_stops_at_graph_limit():
    model = ScriptedModel(*(write(action("again")) for _ in range(10)))
    with pytest.raises(GraphRecursionError):
        await Lab(model).ask("a", "1", "loop")
