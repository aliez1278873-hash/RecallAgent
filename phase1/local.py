"""Run the real model via a short-lived loopback-only llama.cpp process."""

import argparse
import asyncio
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
MODEL = LOCAL / "qwen.gguf"
SHA256 = "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a"
HOST = "127.0.0.1"
STRICT_PROMPT = """You are a personal memory assistant.
{user_info}
System Time: {time}
When asked to save a new fact, call upsert_memory once with content and context only.
Never invent a memory_id. After the tool succeeds reply SAVED.
When asked a question, use only the memories above. Do not call tools.
Output ONLY the requested value, with no surrounding words or punctuation.
If no memory answers the question, output exactly UNKNOWN."""
TOOL_PROMPT = (
    STRICT_PROMPT
    + """
If the user says remember, always emit a native tool call using this exact format:
<tool_call>
{{"name":"upsert_memory","arguments":{{"content":"User prefers tea.","context":"User request"}}}}
</tool_call>
Replace the example fact with the user's actual fact. Never output bare JSON."""
)
CONTEXT_PROMPT = (
    TOOL_PROMPT.replace("{user_info}", "")
    + """
For lookup, read the content of each record at the end of this message.
Example: if a record says 'User prefers drink coffee.', answer 'coffee' when asked
for their favorite drink. Return the value, even if the similarity score is None.
The following records belong to the current user.
{user_info}"""
)


BRIEF_PROMPT = """You are a helpful assistant with persistent memory.
For new memories call upsert_memory with the user's exact statement in content
and a short context. Omit memory_id.
For factual questions extract only the requested name from the saved facts below.
If the saved facts section is empty, say UNKNOWN.
Saved facts:
{user_info}"""


def verify_model():
    """Check the model digest before loading the GGUF file."""
    digest = hashlib.sha256()
    with MODEL.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("Invalid .local/qwen.gguf SHA256")


def restrict_network(event, args):
    """Fail closed if a Python client attempts a non-loopback connection."""
    if event == "socket.connect" and args[1][0] not in {HOST, "::1"}:
        raise RuntimeError("Only loopback is allowed in this demo")


@contextmanager
def server():
    """Start a private server, wait for readiness and stop it on exit."""
    verify_model()
    for key in list(os.environ):
        if key.startswith(
            ("OPENAI_", "LANGCHAIN_", "LANGSMITH_", "LLAMA_ARG_")
        ) or key in {
            "ANTHROPIC_API_KEY",
            "SYSTEM_PROMPT",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
        }:
            del os.environ[key]
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    url = f"http://{HOST}:{port}"
    os.environ.update(
        OPENAI_API_KEY="local-only",
        OPENAI_API_BASE=url + "/v1",
        OPENAI_BASE_URL=url + "/v1",
        MODEL="openai/recall-local",
        LANGSMITH_TRACING="false",
        LANGSMITH_TEST_TRACKING="false",
        NO_PROXY="*",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    sys.addaudithook(restrict_network)
    command = [
        str(LOCAL / "llama" / "llama-server.exe"),
        "-m",
        str(MODEL),
        "--offline",
        "--host",
        HOST,
        "--port",
        str(port),
        "--no-webui",
        "--alias",
        "recall-local",
        "--jinja",
        "--reasoning",
        "off",
        "--temp",
        "0",
        "--seed",
        "42",
        "-c",
        "4096",
        "-np",
        "1",
        "-n",
        "256",
    ]
    client = build_opener(ProxyHandler({}))
    with (LOCAL / "server.log").open("wb") as log:
        proc = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited. See .local/server.log")
                try:
                    with client.open(url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except URLError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("See .local/server.log")
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)


async def run(mode):
    """Exercise the original model loader with the local OpenAI-compatible endpoint."""
    from phase1.lab import Lab

    prompts = {
        "strict": STRICT_PROMPT,
        "tool": TOOL_PROMPT,
        "context": CONTEXT_PROMPT,
        "brief": BRIEF_PROMPT,
        "chat-brief": BRIEF_PROMPT,
    }
    lab = Lab(None, prompts[mode]) if mode in prompts else Lab(None)
    if mode in {"chat", "chat-brief"}:
        print("Local Qwen3 | /switch USER SESSION | /exit | RAM only")  # noqa: T201
        user, session = "alice", "1"
        while True:
            try:
                text = input(f"{user}/{session}> ").strip()
            except EOFError:
                return
            if text == "/exit":
                return
            if text.startswith("/switch"):
                parts = text.split()
                if len(parts) == 3 and parts[1] != "default":
                    _, user, session = parts
                continue
            if text:
                print(  # noqa: T201
                    json.dumps(
                        await lab.ask(user, session, text), ensure_ascii=False, indent=2
                    )
                )

    query = "What is my favorite editor? Reply with its name only, or UNKNOWN if it is not in memory."
    rows = []
    for user, session, text in [
        (
            "alice",
            "1",
            "Please remember my favorite editor is Zed. Save this fact using upsert_memory.",
        ),
        ("alice", "2", query),
        ("bob", "2", query),
    ]:
        row = await lab.ask(user, session, text)
        rows.append(row)
    save, recall, other = rows
    checks = {
        "wrote_zed": any(
            "zed" in item["content"].lower() for item in save["memories"].values()
        ),
        "recalled_zed": recall["events"][-1]["content"].strip().lower() == "zed",
        "other_unknown": other["events"][-1]["content"].strip().upper() == "UNKNOWN",
        "no_query_writes": all(len(row["events"]) == 1 for row in [recall, other]),
    }
    report = dict(
        model="Qwen3-1.7B-Q8_0",
        sha256=SHA256,
        server="llama.cpp b13361",
        prompt=mode if mode in prompts else "upstream",
        checks=checks,
        turns=rows,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))  # noqa: T201
    if not all(checks.values()):
        raise SystemExit(1)


def main():
    """Select the real-model smoke test, interactive chat or upstream tests."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=[
            "smoke",
            "strict",
            "tool",
            "context",
            "brief",
            "chat",
            "chat-brief",
            "upstream",
            "upstream-tool",
            "upstream-brief",
        ],
        default="smoke",
        nargs="?",
    )
    mode = parser.parse_args().mode
    with server():
        if mode in {"upstream", "upstream-tool", "upstream-brief"}:
            if mode == "upstream-tool":
                os.environ["SYSTEM_PROMPT"] = TOOL_PROMPT
            if mode == "upstream-brief":
                os.environ["SYSTEM_PROMPT"] = BRIEF_PROMPT
            import pytest

            raise SystemExit(
                pytest.main(
                    [
                        "-p",
                        "anyio.pytest_plugin",
                        "-q",
                        str(ROOT / "tests" / "integration_tests"),
                        "--tb=short",
                    ]
                )
            )
        asyncio.run(run(mode))


if __name__ == "__main__":
    main()
